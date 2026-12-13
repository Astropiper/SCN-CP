"""Training objectives for species discrimination."""

import torch
from torch import Tensor
from torch.nn import functional as F


def species_separation(
    embeddings: Tensor,
    cls_tokens: Tensor,
    targets: Tensor,
    row_ids: Tensor,
    margin: float,
    *,
    class_scores: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the hinge sum, valid anchor count, and margin violation count.

    Mine neighbors in frozen CLS space. With class scores, compare the
    correct species to the hard negative's species instead of comparing samples.
    """
    with torch.no_grad():
        cls_features = F.normalize(cls_tokens, dim=1)
        similarities = cls_features @ cls_features.T
        same_species = targets[:, None] == targets[None, :]
        negatives = ~same_species
        valid = negatives.any(dim=1)
        negative_index = similarities.masked_fill(~negatives, -torch.inf).argmax(dim=1)

    if class_scores is None:
        positives = same_species & (row_ids[:, None] != row_ids[None, :])
        valid = valid & positives.any(dim=1)
        positive_index = similarities.masked_fill(~positives, -torch.inf).argmax(dim=1)
        positive_scores = (embeddings * embeddings[positive_index]).sum(dim=1)
        negative_scores = (embeddings * embeddings[negative_index]).sum(dim=1)
    else:
        positive_scores = class_scores.gather(1, targets[:, None]).squeeze(1)
        negative_scores = class_scores.gather(1, targets[negative_index, None]).squeeze(1)

    penalties = F.relu(margin + negative_scores - positive_scores).masked_fill(~valid, 0.0)
    return penalties.sum(), valid.sum(), (penalties > 0).sum()
