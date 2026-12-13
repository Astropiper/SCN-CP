"""Freeze a per-image mask over the cached spatial tokens of each new class batch."""

import numpy as np
import torch
from torch.nn import functional as F

from .features import FeatureCache
from .model import BirdClassifier
from .runtime import transfer_tokens


class StageMemory:
    """Read new training rows with their fixed mask. Column zero is the untouched CLS."""

    def __init__(self, cache: FeatureCache, indices: np.ndarray, dropped: np.ndarray):
        self.cache = cache
        self.dropped = dropped
        self.positions = np.full(len(cache.labels), -1, dtype=np.intp)
        self.positions[indices] = np.arange(len(indices))

    def read(self, indices: np.ndarray) -> torch.Tensor:
        positions = self.positions[indices]
        if np.any(positions < 0):
            raise ValueError("Memory masks only cover the current training rows")
        tokens = self.cache.read(indices)
        tokens[:, 1:].masked_fill_(torch.from_numpy(self.dropped[positions, :, None]), 0)
        return tokens


def patch_scores(model, combined, patches, attention, preactivation, winners):
    """Mean absolute contribution over current winners, summed across query paths first."""
    norm = model.input_norm
    weight = model.dg_projection.weight * norm.weight
    weight = weight - weight.mean(dim=-1, keepdim=True)
    if winners is not None:
        weight = weight[winners]
        preactivation = preactivation.gather(1, winners)
    weight = weight.unflatten(-1, (attention.size(1) + 1, patches.size(-1)))
    patch_features = (patches - model.descriptor_projection.bias).transpose(1, 2)
    paths = patches.new_zeros((*preactivation.shape, patches.size(1)))
    if model.descriptor_source != "cls-only":
        for query, probability in enumerate(attention.unbind(1)):
            paths.addcmul_(weight[..., query + 1, :] @ patch_features, probability[:, None, :])
    if model.descriptor_source == "patch-mean":
        paths += (weight[..., 0, :] @ patch_features) / patches.size(1)
    # This is a local Softplus effect with the attention and LayerNorm scale held fixed.
    paths.mul_(preactivation.sigmoid().unsqueeze(-1))
    scale = (combined.var(dim=-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
    return paths.abs().mean(dim=1) / scale


@torch.inference_mode()
def prepare_memory(
    model: BirdClassifier, cache: FeatureCache, indices: np.ndarray, seen_count: int,
    device: torch.device, batch_size: int, mode: str, fraction: float, rng: np.random.Generator,
) -> tuple[StageMemory, dict]:
    """Score each new training example once and measure the immediate mask intervention."""
    model.eval()
    patch_count = cache.num_patches
    drop_count = min(patch_count - 1, max(1, round(fraction * patch_count)))
    if drop_count < 1:
        raise ValueError("Sparse memory requires at least two patch tokens")
    dropped = np.empty((len(indices), patch_count), dtype=bool)
    methods = ("bottom", "random") if mode == "bottom" else ("random",)
    totals = {method: torch.zeros(3, device=device) for method in methods}
    one_row = np.arange(patch_count)
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        tokens = transfer_tokens(cache.read(rows), device)
        combined, patches, attention = model.pool_descriptors(tokens)
        z = model.dg_projection(model.input_norm(combined))
        response = F.softplus(z)
        clean = model.compete(response)
        prediction = model.classify(clean)[:, :seen_count].argmax(dim=1)

        random_indices = rng.permuted(np.broadcast_to(one_row, (len(rows), patch_count)), axis=1)
        masks = {"random": torch.as_tensor(random_indices[:, :drop_count].copy(), device=device)}
        if mode == "bottom":
            winners = (response.topk(model.active_units, sorted=False).indices
                       if model.active_units < response.size(1) else None)
            scores = patch_scores(model, combined, patches, attention, z, winners)
            masks["bottom"] = scores.argsort(dim=1, stable=True)[:, :drop_count]
        for method, selected in masks.items():
            mask = torch.zeros((len(rows), patch_count), dtype=torch.bool, device=device)
            mask.scatter_(1, selected, True)
            masked_tokens = tokens.clone()
            masked_tokens[:, 1:].masked_fill_(mask.unsqueeze(-1), 0)
            masked = model.encode(masked_tokens)
            masked_prediction = model.classify(masked)[:, :seen_count].argmax(dim=1)
            totals[method] += torch.stack((
                ((masked > 0) & (clean > 0)).sum() / model.active_units,
                (masked_prediction == prediction).sum(),
                (masked * clean).sum(),
            ))
            if method == mode:
                dropped[start : start + len(rows)] = mask.cpu().numpy()

    probe = {}
    for method, total in totals.items():
        retained, agreement, cosine = (total / len(indices)).tolist()
        probe[method] = dict(winner_retention=retained, prediction_agreement=agreement, code_cosine=cosine)
    return StageMemory(cache, indices, dropped), dict(
        scored_examples=len(indices), dropped_patches_per_example=drop_count,
        patches_per_example=patch_count, immediate_probe=probe,
    )
