from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IncrementalProtocol:
    stages: tuple[np.ndarray, ...]
    class_order: np.ndarray
    class_to_column: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray


def make_protocol(
    labels: np.ndarray,
    is_train: np.ndarray,
    base_classes: int,
    classes_per_stage: int,
    validation_fraction: float,
    seed: int,
    validation: np.ndarray | None = None,
) -> IncrementalProtocol:
    """Subdivide the official training split and reveal classes in seeded order."""
    if labels.ndim != 1 or is_train.shape != labels.shape or is_train.dtype != np.bool_:
        raise ValueError("Expected one class label and one boolean split flag per image")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Class labels must be integers")
    classes = np.unique(labels)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Class labels must be contiguous and start at zero")
    if not 1 <= base_classes <= len(classes) or classes_per_stage < 1:
        raise ValueError("Invalid base or incremental class count for this cache")
    if not 0 <= validation_fraction < 1:
        raise ValueError("Validation fraction must be in [0, 1)")
    if seed < 0:
        raise ValueError("Seed must be non-negative")

    if validation is not None:
        if (
            validation.shape != labels.shape
            or validation.dtype != np.bool_
            or np.any(validation & ~is_train)
            or not np.array_equal(np.unique(labels[validation]), classes)
            or not np.array_equal(np.unique(labels[is_train & ~validation]), classes)
        ):
            raise ValueError(
                "Official validation must be inside trainval and leave training rows per class"
            )
    order_seed, split_seed = np.random.SeedSequence(seed).spawn(2)
    order = np.random.default_rng(order_seed).permutation(classes)
    class_to_column = np.argsort(order)
    stages = [order[:base_classes]]
    stages.extend(
        order[start : start + classes_per_stage]
        for start in range(base_classes, len(classes), classes_per_stage)
    )

    rng = np.random.default_rng(split_seed)
    train_groups = []
    validation_groups = []
    for label in classes:
        indices = np.flatnonzero(is_train & (labels == label))
        if len(indices) == 0 or not np.any(~is_train & (labels == label)):
            raise ValueError(f"Class {label} must have both official train and test images")
        if validation is not None:
            validation_groups.append(indices[validation[indices]])
            train_groups.append(indices[~validation[indices]])
            continue
        shuffled = rng.permutation(indices)
        validation_count = 0
        if validation_fraction > 0 and len(indices) > 1:
            validation_count = min(
                len(indices) - 1, max(1, round(len(indices) * validation_fraction))
            )
        validation_groups.append(shuffled[:validation_count])
        train_groups.append(shuffled[validation_count:])

    return IncrementalProtocol(
        stages=tuple(stages),
        class_order=order,
        class_to_column=class_to_column,
        train_indices=np.sort(np.concatenate(train_groups)),
        validation_indices=np.sort(np.concatenate(validation_groups)),
        test_indices=np.flatnonzero(~is_train),
    )
