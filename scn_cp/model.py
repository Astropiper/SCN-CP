"""A part-aware classifier with an optional DG competition mask."""

from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .spikes import read_counts, simulate
from .dg_circuit import DGCircuit, connection_mask


DESCRIPTOR_SOURCES = ("full", "cls-only", "patch-only", "patch-mean")


class BirdClassifier(nn.Module):
    """Classify frozen encoder tokens using a shared cosine classifier."""

    logit_scale = 16.0

    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 768,
        local_queries: int = 4,
        descriptor_dim: int = 128,
        dg_width: int = 2048,
        active_fraction: float = 0.10,
        dg: bool = True,
        spike_steps: int = 0,
        spike_competition: str = "readout",
        descriptor_source: str = "full",
        dynamic_k: bool = False,
        dg_circuit: str | None = None,
        ec_fraction: float = 1.0,
        mask_seed: int = 0,
    ) -> None:
        super().__init__()
        if min(num_classes, feature_dim, local_queries, descriptor_dim, dg_width) < 1:
            raise ValueError("Class count and model dimensions must be positive.")
        if not 0.0 < active_fraction <= 1.0:
            raise ValueError("active_fraction must be in (0, 1].")
        if descriptor_source not in DESCRIPTOR_SOURCES:
            raise ValueError(f"Unknown descriptor source: {descriptor_source}")
        self.descriptor_source = descriptor_source
        if dynamic_k and (not dg or spike_steps):
            raise ValueError("Dynamic competition requires analog DG")
        self.dynamic_k = dynamic_k
        if dg_circuit and (not dg or spike_steps or dynamic_k):
            raise ValueError("DG circuits require analog DG without dynamic Top-k.")

        if spike_steps < 0 or spike_competition not in {"readout", "step", "both"}:
            raise ValueError("Invalid spike simulation settings.")
        if spike_competition != "readout" and (not spike_steps or not dg):
            raise ValueError("Per-step competition requires --dg and positive --spike-steps.")
        k = max(1, round(dg_width * active_fraction))
        self.spike_steps = spike_steps
        self.step_cap = k if spike_competition in {"step", "both"} else None
        self.active_units = k if dg and spike_competition != "step" else dg_width
        self.descriptor_projection = nn.Linear(feature_dim, descriptor_dim)
        self.part_queries = nn.Parameter(torch.randn(local_queries, descriptor_dim))
        self.attention_scale = 1.0 / sqrt(descriptor_dim)

        combined_dim = (local_queries + 1) * descriptor_dim
        self.input_norm = nn.LayerNorm(combined_dim)
        self.dg_projection = nn.Linear(combined_dim, dg_width)
        self.class_weights = nn.Parameter(torch.empty(num_classes, dg_width))
        nn.init.normal_(self.class_weights, std=0.02)
        self.ec_fraction = ec_fraction
        self.register_buffer(
            "ec_mask",
            connection_mask(dg_width, local_queries + 1, descriptor_dim, ec_fraction, mask_seed),
        )
        self.circuit = (
            DGCircuit(combined_dim, dg_width, dg_circuit, active_fraction) if dg_circuit else None
        )

    def pool_descriptors(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the fused descriptor, projected patches, and query attention."""
        if (
            tokens.ndim != 3
            or tokens.shape[1] < 2
            or tokens.shape[2] != self.descriptor_projection.in_features
        ):
            raise ValueError("Expected [batch, 1 + patches, feature_dim] tokens.")

        descriptors = self.descriptor_projection(
            tokens.to(dtype=self.descriptor_projection.weight.dtype)
        )
        global_descriptor = descriptors[:, 0]
        patches = descriptors[:, 1:]
        scores = (self.part_queries @ patches.transpose(-1, -2)) * self.attention_scale
        attention = scores.softmax(dim=-1)
        local_descriptors = attention @ patches
        if self.descriptor_source == "cls-only":
            local_descriptors = torch.zeros_like(local_descriptors)
        elif self.descriptor_source == "patch-only":
            global_descriptor = torch.zeros_like(global_descriptor)
        elif self.descriptor_source == "patch-mean":
            global_descriptor = patches.mean(dim=1)
        combined = torch.cat((global_descriptor, local_descriptors.flatten(1)), dim=-1)
        return combined, patches, attention

    def descriptors(self, tokens: Tensor) -> Tensor:
        """Normalized input to the DG projection, reusable while the front end is fixed."""
        combined, _, _ = self.pool_descriptors(tokens)
        return self.input_norm(combined)

    def participation_k(self, response: Tensor) -> Tensor:
        """Effective fraction of responding units, per image. Never use batch statistics."""
        x = response.detach().float()
        fraction = x.mean(-1, keepdim=True).square() / x.square().mean(-1, keepdim=True).clamp_min(
            1e-20
        )
        # 75% participation is the nominal budget, 50% and 100% give half and twice k.
        scale = torch.exp2((4 * (fraction - 0.75)).clamp(-1, 1))
        return (
            (self.active_units * scale)
            .round()
            .long()
            .clamp((self.active_units + 1) // 2, x.shape[-1])
        )

    def compete(self, response: Tensor) -> Tensor:
        """Return either a normalized count code or the ordinary analog code."""
        if self.circuit is not None:
            return F.normalize(response, dim=-1)
        if self.spike_steps:
            events = simulate(response, self.spike_steps, self.step_cap)
            return read_counts(events, response, self.active_units)
        if self.dynamic_k:
            count = self.participation_k(response)
            cap = min(2 * self.active_units, response.shape[-1])
            values, indices = response.topk(cap, dim=-1, sorted=True)
            values = values * (torch.arange(cap, device=response.device) < count)
            response = torch.zeros_like(response).scatter(-1, indices, values)
        elif self.active_units < response.shape[-1]:
            values, indices = response.topk(self.active_units, dim=-1, sorted=False)
            response = torch.zeros_like(response).scatter(-1, indices, values)
        return F.normalize(response, dim=-1)

    def responses(self, tokens: Tensor) -> Tensor:
        ec = self.descriptors(tokens)
        if self.ec_mask is None:
            drive = self.dg_projection(ec)
        else:
            weight = self.dg_projection.weight * self.ec_mask / sqrt(self.ec_fraction)
            drive = F.linear(ec, weight, self.dg_projection.bias)
        return self.circuit(ec, drive) if self.circuit is not None else F.softplus(drive)

    def encode(self, tokens: Tensor) -> Tensor:
        return self.compete(self.responses(tokens))

    def classify(self, embeddings: Tensor) -> Tensor:
        class_directions = F.normalize(self.class_weights, dim=-1)
        return self.logit_scale * F.linear(embeddings, class_directions)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.classify(self.encode(tokens))
