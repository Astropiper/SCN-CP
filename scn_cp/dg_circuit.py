"""Rate-based DG alternatives. Fast state is local to one image, thresholds persist."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("threshold", "ffi", "fbi", "both")
GROUP_SIZE = 64


def connection_mask(width, slots, dim, fraction, seed):
    """Nested fixed fan-in per descriptor slot, independent of model initialization."""
    if fraction == 1:
        return None
    if fraction not in (0.25, 0.5) or not (dim * fraction).is_integer():
        raise ValueError("Use 25%, 50% or 100% with integral fan-in per descriptor.")
    rng = torch.Generator().manual_seed(seed)
    order = torch.rand(width, slots, dim, generator=rng).argsort(-1)
    mask = torch.zeros_like(order, dtype=torch.bool)
    mask.scatter_(-1, order[..., : int(dim * fraction)], True)
    return mask.flatten(1)


class DGCircuit(nn.Module):
    """Leaky GC potentials, optional EC-driven and GC-driven inhibitory rates."""

    def __init__(self, inputs, width, mode, target):
        super().__init__()
        if mode not in MODES or width % GROUP_SIZE:
            raise ValueError("Expected a DG circuit mode and a multiple of 64 GCs.")
        self.target = target
        self.feedback = mode in ("fbi", "both")
        self.ffi = None
        if mode in ("ffi", "both"):
            self.ffi = nn.Linear(inputs, width // GROUP_SIZE)
            nn.init.constant_(self.ffi.bias, 0.5)
        self.register_buffer("threshold", torch.full((width,), 1.5))

    def forward(self, ec, drive, steps=5):
        # Across cells in one image only. No batch statistics or state across images.
        net = F.layer_norm(drive, (drive.shape[-1],)) - self.threshold
        net = net.unflatten(-1, (-1, GROUP_SIZE))
        if self.ffi is not None:
            net = net - 0.35 * F.relu(self.ffi(ec)).unsqueeze(-1)
        potential = inhibition = 0.0
        for _ in range(steps):
            potential = 0.5 * potential + 0.5 * (net - inhibition)
            rates = F.relu(potential)
            if self.feedback:
                inhibition = 0.5 * inhibition + 0.5 * 6.0 * rates.mean(-1, keepdim=True)
        return rates.flatten(1)

    @torch.no_grad()
    def adapt(self, codes):
        """Called once after each optimizer step, never by forward or evaluation."""
        if not self.training:
            raise RuntimeError("Evaluation must leave DG thresholds unchanged.")
        error = (codes > 0).float().mean(0) - self.target
        self.threshold.add_(0.04 * error + 0.6 * error.mean()).clamp_(0.0, 4.0)
