"""Trace a fixed image's analog DG winners back to contextual encoder tokens."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import BirdClassifier


@torch.no_grad()
def decompose(model: BirdClassifier, tokens: Tensor) -> dict[str, Tensor]:
    """Split each winning pre-Softplus score into CLS, affine terms and query × patch paths.

    The attention probabilities and LayerNorm scale are those of this forward pass.
    LayerNorm centering is applied to the effective weights by linearity. Descriptor
    bias occurs once per block because each query's attention sums to one.
    """
    if model.spike_steps or model.active_units >= model.dg_projection.out_features:
        raise ValueError("Expected an analog classifier with Top-k enabled")
    if tokens.ndim != 2 or len(tokens) < 3:
        raise ValueError("Expected one CLS token followed by at least two patches")
    layer, norm, head = model.descriptor_projection, model.input_norm, model.dg_projection
    tokens = tokens.to(layer.weight)
    z = head(model.descriptors(tokens[None]))[0]
    response = F.softplus(z)
    code = model.compete(response[None])[0]
    active = code.nonzero().flatten()
    units = active[response[active].argsort(descending=True, stable=True)]
    if len(units) != model.active_units:
        raise ValueError("Unexpected number of nonzero DG winners")

    d = layer(tokens)
    attention = ((model.part_queries @ d[1:].T) * model.attention_scale).softmax(-1)
    combined = torch.cat((d[:1], attention @ d[1:])).flatten()
    sigma = (combined.var(unbiased=False) + norm.eps).sqrt()
    weight = head.weight[units] * norm.weight
    effective = ((weight - weight.mean(1, keepdim=True)) / sigma).reshape(len(units), -1, d.size(1))
    features = F.linear(tokens, layer.weight)
    cls = effective[:, 0] @ features[0]
    paths = (effective[:, 1:] @ features[1:].T) * attention
    bias = head.bias[units] + head.weight[units] @ norm.bias + effective.sum(1) @ layer.bias
    patch = paths.sum(1)
    reconstructed = cls + bias + patch.sum(1)
    torch.testing.assert_close(reconstructed, z[units], atol=2e-5, rtol=2e-5)
    return dict(units=units, preactivation=z[units], response=response[units], code=code[units],
                attention=attention, cls=cls, bias=bias, paths=paths, patch=patch,
                residual=reconstructed-z[units])


@torch.no_grad()
def intervention(model: BirdClassifier, units: Tensor, clean: Tensor, batches) -> dict[str, Tensor]:
    """Recompute all competitors. Rows are original winners, columns are perturbations."""
    def score(block):
        return F.softplus(model.dg_projection(model.descriptors(block)))

    base = score(clean[None])[0]
    changed = torch.cat([score(block) for block in batches])
    values = changed[:, units].T
    ranks = changed.argsort(dim=1, descending=True, stable=True).argsort(dim=1) + 1
    clean_rank = base.argsort(descending=True, stable=True).argsort() + 1
    return dict(original=base[units], original_rank=clean_rank[units], drop=base[units, None]-values,
                rank=ranks[:, units].T, retained=(model.compete(changed)[:, units] > 0).T)


def without_each_patch(tokens: Tensor, batch_size: int = 8):
    """Remove one contextual token, keeping CLS and all other tokens unchanged."""
    ids = torch.arange(len(tokens), device=tokens.device)
    for removed in ids[1:].split(batch_size):
        keep = ids.expand(len(removed), -1)
        yield tokens[keep[keep != removed[:, None]].reshape(len(removed), -1)]


@torch.no_grad()
def class_paths(model: BirdClassifier, trace: dict[str, Tensor], target: int) -> dict[str, Tensor]:
    """Allocate one logit along the actual active paths, without perturbing tokens.

    Hold attention, LayerNorm scale, winners and the L2 denominator at their observed
    values. Use the Softplus secant from zero, assigning Softplus(0) to an offset.
    This conditional decomposition preserves signs and reconstructs the target logit.
    """
    units, z = trace["units"], trace["preactivation"]
    offset = F.softplus(z.new_zeros(()))
    # The derivative at z=0 is 1/2. Use higher precision near the removable singularity.
    zd = z.double()
    slope = torch.where(zd == 0, .5, (F.softplus(zd) - F.softplus(zd.new_zeros(()))) / zd).to(z)
    weight = F.normalize(model.class_weights[target], dim=0)[units] * model.logit_scale
    factor = weight / trace["response"].norm().clamp_min(1e-12)
    gain = factor * slope
    by_unit = gain[:, None] * trace["patch"]
    cls = gain @ trace["cls"]
    bias = gain @ trace["bias"] + offset * factor.sum()
    patch = by_unit.sum(0)
    logit = weight @ trace["code"]
    torch.testing.assert_close(patch.sum() + cls + bias, logit, atol=1e-5, rtol=1e-5)
    return dict(logit=logit, cls=cls, bias=bias, patch=patch, by_unit=by_unit, gain=gain)
