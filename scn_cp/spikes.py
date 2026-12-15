"""Deterministic, current-driven leaky integrate-and-fire (LIF) projection."""

import torch
from torch import Tensor


def fire(distance: Tensor) -> Tensor:
    """Binary forward spike with the derivative of a fast sigmoid in backward."""
    event = (distance >= 0).to(distance.dtype)
    if not torch.is_grad_enabled() or not distance.requires_grad:
        return event
    smooth = distance / (1 + 5 * distance.abs())
    return event + (smooth - smooth.detach())


def simulate(response: Tensor, steps: int, cap: int | None = None) -> Tensor:
    """Return [time, image, unit] spikes. Each image starts with zero potential."""
    if steps < 1 or (cap is not None and not 1 <= cap <= response.size(-1)):
        raise ValueError("LIF needs positive steps and a valid per-step limit.")
    current = response / 3.0
    potential = torch.zeros_like(current)
    events = []
    for _ in range(steps):
        potential = 0.9 * potential + current
        if cap is None:
            event = fire(potential - 1.0)
        else:
            # A suppressed unit keeps its voltage and can win in a later step.
            values, indices = potential.topk(cap, dim=-1, sorted=False)
            event = torch.zeros_like(potential).scatter(-1, indices, fire(values - 1.0))
        events.append(event)
        potential = potential - event.detach()
    return torch.stack(events)


def read_counts(events: Tensor, response: Tensor, limit: int) -> Tensor:
    """Rank by spike count, breaking ties by drive. Only counts reach the head."""
    counts = events.sum(0)
    if limit < response.shape[-1]:
        drive = response.detach()
        rank = counts.detach() + 0.5 * drive / (1 + drive)
        indices = rank.topk(limit, dim=-1, sorted=False).indices
        counts = torch.zeros_like(counts).scatter(-1, indices, counts.gather(-1, indices))
    # A completely silent image stays zero, with bounded backward gradients.
    return counts / counts.norm(dim=-1, keepdim=True).clamp_min(1.0)
