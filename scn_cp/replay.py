from collections.abc import Callable
from math import prod
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .features import FeatureCache


class ReplayBuffer:
    """Bound CPU feature and label tensor payload by a shared byte budget."""

    def __init__(self, feature_shape: tuple[int, int], budget_bytes: int, seed: int):
        if len(feature_shape) != 2 or min(feature_shape) <= 0 or budget_bytes < 0 or seed < 0:
            raise ValueError("Invalid replay shape, byte budget, or seed")
        self.feature_shape = feature_shape
        self.budget_bytes = budget_bytes
        self.bytes_per_example = prod(feature_shape) * 2 + 8
        self.capacity = budget_bytes // self.bytes_per_example
        self._seed = seed
        self._sample_rng = np.random.default_rng(seed)
        self._seen_classes: set[int] = set()
        self._tokens = torch.empty((0, *feature_shape), dtype=torch.float16)
        self._labels = torch.empty(0, dtype=torch.int64)

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def used_bytes(self) -> int:
        return self._tokens.nbytes + self._labels.nbytes

    @property
    def labels(self) -> np.ndarray:
        labels = self._labels.numpy()
        labels.flags.writeable = False
        return labels

    def update(
        self,
        cache: "FeatureCache",
        new_indices: np.ndarray,
        read_new: Callable[[np.ndarray], torch.Tensor] | None = None,
    ) -> None:
        if len(new_indices) == 0:
            return
        if not np.all(cache.is_train[new_indices]):
            raise ValueError("Only official training samples may enter replay")

        read_new = cache.read if read_new is None else read_new
        new_labels = cache.labels[new_indices]
        new_classes = set(new_labels.tolist())
        if self._seen_classes & new_classes:
            raise ValueError("Replay updates may only introduce new classes")
        seen_classes = self._seen_classes | new_classes
        quota, remainder = divmod(self.capacity, len(seen_classes))

        # This stable quota order ensures old classes never need previously discarded rows.
        selections = []
        old_labels = self._labels.numpy()
        for rank, label in enumerate(sorted(seen_classes)):
            limit = quota + int(rank < remainder)
            if limit == 0:
                continue
            is_new = label in new_classes
            if is_new:
                available = new_indices[new_labels == label]
                rng = np.random.default_rng([self._seed, label])
                chosen = rng.choice(available, size=min(limit, len(available)), replace=False)
            else:
                chosen = np.flatnonzero(old_labels == label)[:limit]
            if len(chosen):
                selections.append((label, is_new, chosen))

        count = sum(len(indices) for _, _, indices in selections)
        tokens = torch.empty((count, *self.feature_shape), dtype=torch.float16)
        labels = torch.empty(count, dtype=torch.int64)
        start = 0
        for label, is_new, indices in selections:
            end = start + len(indices)
            tokens[start:end] = read_new(indices) if is_new else self._tokens[indices]
            labels[start:end] = label
            start = end

        self._tokens = tokens
        self._labels = labels
        self._seen_classes = seen_classes

    def sample_indices(self, size: int) -> np.ndarray:
        if size < 1 or not len(self):
            raise ValueError("Replay sampling requires a positive size and a nonempty buffer")
        return self._sample_rng.choice(len(self), size=size, replace=size > len(self))

    def sample(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.read(self.sample_indices(size))

    def read(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return self._tokens[rows], self._labels[rows]
