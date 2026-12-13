"""Allocate an epoch of training draws using per-class validation accuracy."""

from collections.abc import Iterator

import numpy as np
import torch

from .features import FeatureCache
from .replay import ReplayBuffer


def allocate_epoch(
    columns: np.ndarray,
    validation_accuracy: list[float | None],
    budget: int,
    review_threshold: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return indices into the combined new and replay pool, with repetitions if needed."""
    available = rng.permutation(np.unique(columns))
    accuracy = np.array([validation_accuracy[column] or 0.0 for column in available])
    eligible = accuracy < review_threshold
    if not np.any(eligible):
        return np.empty(0, dtype=np.intp)

    available = available[eligible]
    weights = 1.0 - accuracy[eligible]
    quotas = budget * weights / weights.sum()
    counts = quotas.astype(int)
    # Largest remainders keep the total fixed and give weaker classes at least as many draws.
    remainder = budget - counts.sum()
    order = np.argsort(-(quotas - counts), kind="stable")
    counts[order[:remainder]] += 1

    draws = []
    for column, count in zip(available, counts):
        if count == 0:
            continue
        rows = np.flatnonzero(columns == column)
        draws.append(rng.choice(rows, size=min(count, len(rows)), replace=False))
        if count > len(rows):
            draws.append(rng.choice(rows, size=count - len(rows), replace=True))
    return rng.permutation(np.concatenate(draws))


def adaptive_batches(
    cache: FeatureCache,
    train_indices: np.ndarray,
    replay: ReplayBuffer | None,
    draws: np.ndarray,
    batch_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, np.ndarray, None]]:
    """Read each batch from current training rows and from the memory buffer."""
    new_pool_size = len(train_indices)
    for offset in range(0, len(draws), batch_size):
        batch = draws[offset : offset + batch_size]
        new_rows = train_indices[batch[batch < new_pool_size]]
        replay_rows = batch[batch >= new_pool_size] - new_pool_size
        if len(replay_rows) == 0:
            yield cache.read(new_rows), torch.from_numpy(cache.labels[new_rows]), new_rows, None
        elif len(new_rows) == 0:
            assert replay is not None
            tokens, labels = replay.read(replay_rows)
            yield tokens, labels, -1 - replay_rows, None
        else:
            assert replay is not None
            tokens, labels = replay.read(replay_rows)
            yield (
                torch.cat((cache.read(new_rows), tokens)),
                torch.cat((torch.from_numpy(cache.labels[new_rows]), labels)),
                np.concatenate((new_rows, -1 - replay_rows)),
                None,
            )
