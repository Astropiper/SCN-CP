"""Training-only surrogate gradients for a fixed hard Top-k forward pass."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def additional_indices(response, selected, mode, generator=None):
    """Select k distinct nonwinners. Exclude the actual winners even at ties."""
    k = selected.size(1)
    if not 0 < 2 * k <= response.size(1):
        raise ValueError("Need at least k nonwinners")
    if mode == "near":
        scores = response.detach().clone()
    elif mode == "random" and generator is not None:
        scores = torch.rand(response.shape, device=response.device, dtype=torch.float64,
                            generator=generator)
    else:
        raise ValueError("Expected near or random with its own generator")
    return scores.scatter_(1, selected, -torch.inf).topk(k, sorted=False).indices


def boundary_code(response, k, mode, generator=None, scale=0.25):
    """Keep the standard forward values and add a zero-valued gradient path."""
    values, selected = response.topk(k, sorted=False)
    extra = additional_indices(response, selected, mode, generator)
    active = torch.zeros_like(response).scatter(1, selected, values)
    r = response.gather(1, extra)
    u = active.scatter(1, extra, scale * (r - r.detach()))
    return F.normalize(u, dim=-1), extra
