"""Optional inference-only associative retrieval on a fixed training memory."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Memory:
    codes: torch.Tensor
    parts: torch.Tensor
    labels: torch.Tensor
    num_classes: int

    @property
    def nbytes(self):
        return self.codes.nbytes + self.parts.nbytes + self.labels.nbytes


def represent(model, tokens):
    """Use the classifier's actual hard code and the four pre-projection local vectors."""
    x = model.descriptors(tokens)
    z = model.compete(F.softplus(model.dg_projection(x)))
    width = model.descriptor_projection.out_features
    local = F.normalize(x[:, width:].reshape(len(x), -1, width), dim=-1)
    return z, local


def blend(query, weights, candidates, gate):
    proposal = F.normalize((weights[..., None] * candidates).sum(dim=1), dim=-1)
    return F.normalize((1 - gate) * query + gate * proposal, dim=-1)


@torch.inference_mode()
def complete(query, parts, bank, *, neighbors=8, temperature=.08, iterations=2):
    """Return four codes for the same cosine head. No ground truth or task ID is supplied."""
    if neighbors < 1 or iterations < 1 or temperature <= 0 or not len(bank.codes):
        raise ValueError("Completion requires a nonempty memory and positive retrieval parameters.")
    state = query
    outputs = {"direct": query}
    for step in range(iterations):
        scores, rows = (state @ bank.codes.T).topk(min(neighbors, len(bank.codes)), dim=1)
        candidates = bank.codes[rows]
        if step == 0:
            outputs["nearest"] = F.normalize(query + candidates[:,0], dim=1)
        weights = (scores / temperature).softmax(1)
        # Keep a direct contribution from the original observation at every iteration.
        state = blend(query, weights, candidates, .5)
    outputs["ca3"] = state
    # CA1-inspired comparison: reweight the retrieved episodes by local agreement,
    # and withhold completion when support is split across different species.
    part_match = (parts[:,None] * bank.parts[rows]).sum(-1).mean(-1)
    weights = ((scores + part_match) / temperature).softmax(1)
    mass = query.new_zeros((len(query), bank.num_classes))
    mass.scatter_add_(1, bank.labels[rows], weights)
    leaders = mass.topk(2, dim=1).values
    gate = .5 * (leaders[:, :1] - leaders[:, 1:])
    outputs["ca3_ca1"] = blend(query, weights, candidates, gate)
    return outputs
