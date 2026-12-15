import numpy as np
import torch
from torch.nn.functional import normalize

from .features import FeatureCache
from .model import BirdClassifier
from .runtime import transfer_tokens


def _batches(indices: np.ndarray, size: int):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def _accuracy(correct: np.ndarray, counts: np.ndarray) -> float | None:
    return float(correct.sum() / counts.sum()) if counts.sum() else None


@torch.inference_mode()
def evaluate(
    model: BirdClassifier,
    cache: FeatureCache,
    indices: np.ndarray,
    class_to_column: np.ndarray,
    seen_count: int,
    device: torch.device,
    batch_size: int,
    first_new_column: int,
) -> dict:
    """Predict among all seen classes and report micro and per-class accuracy."""
    model.eval()
    indices = indices[class_to_column[cache.labels[indices]] < seen_count]
    predicted = []
    for rows in _batches(indices, batch_size):
        predictions = model(transfer_tokens(cache.read(rows), device))
        predicted.append(predictions[:, :seen_count].argmax(dim=1).cpu())
    labels = class_to_column[cache.labels[indices]]
    predictions = torch.cat(predicted).numpy() if predicted else np.empty(0, dtype=np.int64)
    counts = np.bincount(labels, minlength=seen_count)
    correct = np.bincount(labels[predictions == labels], minlength=seen_count)

    return {
        "accuracy": _accuracy(correct, counts),
        "old_accuracy": _accuracy(correct[:first_new_column], counts[:first_new_column]),
        "new_accuracy": _accuracy(correct[first_new_column:], counts[first_new_column:]),
        "class_accuracy": [
            float(hit / total) if total else None for hit, total in zip(correct, counts)
        ],
    }


def _hard_pairs(
    cache: FeatureCache, indices: np.ndarray, batch_size: int, pair_count: int, feature="cls"
):
    num_classes = len(cache.class_names)
    sums = np.zeros((num_classes, cache.feature_dim), dtype=np.float64)
    for rows in _batches(indices, batch_size):
        tokens = cache.read(rows)
        descriptors = (
            tokens[:, 1:].float().mean(dim=1) if feature == "patch-mean" else tokens[:, 0].float()
        )
        np.add.at(sums, cache.labels[rows], normalize(descriptors, dim=1).numpy())

    norms = np.linalg.norm(sums, axis=1)
    valid = np.flatnonzero(norms > 0)
    left, right = np.triu_indices(len(valid), k=1)
    centroids = sums[valid] / norms[valid, None]
    similarities = (centroids @ centroids.T)[left, right]
    best = np.argsort(-similarities, kind="stable")[:pair_count]
    return valid[left[best]], valid[right[best]], similarities[best]


@torch.inference_mode()
def evaluate_separation(
    model: BirdClassifier,
    cache: FeatureCache,
    validation_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    class_to_column: np.ndarray,
    device: torch.device,
    batch_size: int,
    pair_count: int,
    pair_feature: str = "cls",
) -> dict:
    """Measure hard pairs selected once from frozen validation features."""
    if pair_count == 0 or len(validation_indices) == 0:
        return {"pair_count": 0}
    left, right, baseline_similarities = _hard_pairs(
        cache, validation_indices, batch_size, pair_count, pair_feature
    )
    if len(left) == 0:
        return {"pair_count": 0}

    model.eval()
    num_classes = len(cache.class_names)
    column_to_class = np.argsort(class_to_column)
    labels = cache.labels[evaluation_indices]
    counts = np.bincount(labels, minlength=num_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    squared_norms = np.zeros(num_classes, dtype=np.float64)
    width = (
        model.metric_width if hasattr(model, "metric_width") else model.dg_projection.out_features
    )
    sums = np.zeros((num_classes, width), dtype=np.float64)
    dynamic = getattr(model, "dynamic_k", False) or getattr(model, "circuit", None) is not None
    supports = np.zeros_like(sums) if dynamic or model.active_units < sums.shape[1] else None
    support_scale = 1 if dynamic else model.active_units
    nonempty = np.zeros(num_classes, dtype=np.int64)
    selected = np.unique(np.concatenate((left, right)))
    rows_to_read = evaluation_indices[np.isin(labels, selected)]
    score_blocks = []
    for rows in _batches(rows_to_read, batch_size):
        batch_labels = cache.labels[rows]
        tokens = transfer_tokens(cache.read(rows), device)
        embeddings = model.encode(tokens)
        codes = embeddings.cpu().numpy().astype(np.float64)
        scores = model.classify(embeddings).cpu().numpy()
        score_blocks.append(scores)
        predictions = column_to_class[scores.argmax(axis=1)]
        np.add.at(sums, batch_labels, codes)
        if supports is not None:
            mask = codes > 0
            if dynamic:
                size = mask.sum(axis=1)
                np.add.at(nonempty, batch_labels, size > 0)
                mask = mask / np.sqrt(np.maximum(size[:, None], 1))
            np.add.at(supports, batch_labels, mask)
        np.add.at(squared_norms, batch_labels, np.einsum("ij,ij->i", codes, codes))
        np.add.at(confusion, (batch_labels, predictions), 1)

    sufficient = selected[counts[selected] > 1]
    # Each centroid dot product below equals the average cosine over all cross-image pairs.
    within = (
        np.einsum("ij,ij->i", sums[sufficient], sums[sufficient]) - squared_norms[sufficient]
    ) / (counts[sufficient] * (counts[sufficient] - 1))
    pairs = []
    if not score_blocks:
        return {"pair_count": 0}
    scores = np.concatenate(score_blocks)
    selected_labels = cache.labels[rows_to_read]
    for a, b, baseline in zip(left, right, baseline_similarities):
        if counts[a] == 0 or counts[b] == 0:
            continue
        a_column, b_column = class_to_column[[a, b]]
        pair_labels = (selected_labels == a) | (selected_labels == b)
        score_difference = scores[pair_labels, a_column] - scores[pair_labels, b_column]
        true_a = selected_labels[pair_labels] == a
        predicts_a = (score_difference > 0) | ((score_difference == 0) & (a_column < b_column))
        # AUC of s_a - s_b is invariant to a constant shift in the pair's decision boundary.
        differences = score_difference[true_a, None] - score_difference[~true_a]
        extra = {"pairwise_auc": float((differences > 0).mean() + 0.5 * (differences == 0).mean())}
        if supports is not None:
            extra["between_support_overlap"] = float(
                supports[a] @ supports[b] / (counts[a] * counts[b] * support_scale)
            )
        pairs.append(
            {
                **extra,
                "class_ids": [int(a), int(b)],
                "class_names": [cache.class_names[a], cache.class_names[b]],
                f"validation_{pair_feature.replace('-', '_')}_cosine": float(baseline),
                "between_class_cosine": float((sums[a] @ sums[b]) / (counts[a] * counts[b])),
                "cross_species_confusion_rate": float(
                    (confusion[a, b] + confusion[b, a]) / (counts[a] + counts[b])
                ),
                "pairwise_error_rate": float((predicts_a != true_a).mean()),
                "mean_pairwise_logit_margin": float(
                    np.where(true_a, score_difference, -score_difference).mean()
                ),
            }
        )

    if not pairs:
        return {"pair_count": 0}
    within_mean = float(within.mean()) if len(within) else None
    between_mean = float(np.mean([pair["between_class_cosine"] for pair in pairs]))
    support_stats = {}
    if supports is not None:
        # For each unit used by m images there are m*(m-1) ordered distinct-image pairs.
        uses = supports[sufficient]
        # For variable k, use cosine between binary masks and subtract self-pairs.
        numerator = (
            (uses**2).sum(axis=1) - nonempty[sufficient]
            if dynamic
            else (uses * (uses - 1)).sum(axis=1)
        )
        overlaps = numerator / (counts[sufficient] * (counts[sufficient] - 1) * support_scale)
        support_stats = {
            "within_support_overlap": float(overlaps.mean()) if len(overlaps) else None,
            "between_support_overlap": float(
                np.mean([p["between_support_overlap"] for p in pairs])
            ),
        }
    return {
        **support_stats,
        **({"pair_feature": pair_feature} if pair_feature != "cls" else {}),
        "pairwise_auc": float(np.mean([p["pairwise_auc"] for p in pairs])),
        "pair_count": len(pairs),
        "within_class_cosine": within_mean,
        "between_class_cosine": between_mean,
        "cosine_gap": within_mean - between_mean if within_mean is not None else None,
        "cross_species_confusion_rate": float(
            np.mean([pair["cross_species_confusion_rate"] for pair in pairs])
        ),
        "pairwise_error_rate": float(np.mean([pair["pairwise_error_rate"] for pair in pairs])),
        "mean_pairwise_logit_margin": float(
            np.mean([pair["mean_pairwise_logit_margin"] for pair in pairs])
        ),
        "pairs": pairs,
    }
