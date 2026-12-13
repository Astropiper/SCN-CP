"""Aggregate matched runs and evaluate the *same* training-triggered pairs on held-out images."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from run_correction import GROUPS, read
from scn_cp.features import FeatureCache
from scn_cp.model import BirdClassifier

COMPARISONS = {
    "dg-projection": ("dg-ce", "dg-random-projection"),
    "dg-all": ("dg-ce", "dg-random-all"),
    "dense-projection": ("dense-ce", "dense-random-projection"),
    "dense-all": ("dense-ce", "dense-random-all"),
}


def mean_dict(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key in rows[0] if all(key in row for row in rows)}


def events(path, run, metrics):
    """Check every matched step, including the source of each half of the extra batch."""
    order = np.argsort(run["class_order"])
    seen = set()
    counts = Counter()
    schedule = []
    if run["arguments"]["correction"] == "off":
        return counts, schedule
    stages = read(path / "correction_schedule.json")
    assert len(stages) == len(metrics["stages"])
    for si, (epochs, stage) in enumerate(zip(stages, metrics["stages"])):
        old = seen.copy()
        seen.update(stage["new_classes"])
        assert len(epochs) == len(stage["epoch_correction"])
        for ei, (steps, log) in enumerate(zip(epochs, stage["epoch_correction"])):
            assert len(steps) == log["steps"] == len(set(i for i, _, _ in steps))
            assert sum(4 * ((a in old) + (b in old)) for _, a, b in steps) == log["replay_draws"]
            for batch, a, b in steps:
                assert a != b and max(order[a], order[b]) < len(seen)
                counts[tuple(sorted([a, b]))] += 1
                schedule.append((si, ei, batch, a in old, b in old))
    return counts, schedule


def summary(metrics, counts):
    sep = metrics["separation"]
    final = metrics["stages"][-1]
    result = {
        "top1": metrics["final_accuracy"], "old_top1": final["old_accuracy"], "new_top1": final["new_accuracy"],
        "stage_mean_top1": metrics["average_stage_accuracy"], "forgetting": metrics["old_class_forgetting"],
        "replay_bytes": final["replay_bytes_after_stage"], "seconds": metrics["elapsed_seconds"],
        "confusion": sep["cross_species_confusion_rate"], "binary_error": sep["pairwise_error_rate"],
        "auc": sep["pairwise_auc"], "cosine_gap": sep["cosine_gap"],
        "between_cosine": sep["between_class_cosine"], "within_cosine": sep["within_class_cosine"],
    }
    if "within_support_overlap" in sep:
        result.update(within=sep["within_support_overlap"], between=sep["between_support_overlap"],
                      support_gap=sep["within_support_overlap"] - sep["between_support_overlap"])
    steps = sum(counts.values())
    result["steps"] = steps
    if steps:
        log = [ep for stage in metrics["stages"] for ep in stage["epoch_correction"] if ep["steps"]]
        result.update(unique_pairs=len(counts), draws=sum(e["draws"] for e in log),
                      replay_draws=sum(e["replay_draws"] for e in log))
        hard = [counts[tuple(pair["class_ids"])] for pair in sep["pairs"]]
        result.update(hard_pairs_reached=sum(n > 0 for n in hard), hard_pair_steps=sum(hard))
        for field in ("anchor_correct_before", "anchor_correct_after", "anchor_fixed",
                      "anchor_support_replaced", "within_before", "within_after", "between_before", "between_after"):
            if field in log[0]:
                result[field] = sum(ep[field] * ep["steps"] for ep in log) / steps
        denom = 1 - result["anchor_correct_before"]
        if denom > 1e-6:
            result["fixed_of_remaining"] = result["anchor_fixed"] / denom
        result["anchor_net_gain"] = result["anchor_correct_after"] - result["anchor_correct_before"]
    return result


@torch.inference_mode()
def predict(path, cache, test, run):
    ck = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    assert ck["encoder_cache"] == cache.metadata and ck["class_order"] == run["class_order"]
    model = BirdClassifier(**ck["model_args"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    blocks = [model(cache.read(test[i:i+32])) for i in range(0, len(test), 32)]
    return torch.cat(blocks).numpy()


def on_pairs(scores, columns, labels, pairs):
    """Each unique species pair receives equal weight, regardless of trigger frequency."""
    preds = np.argsort(columns)[scores.argmax(axis=1)]
    by_class = [np.flatnonzero(labels == c) for c in range(len(columns))]
    results = {}
    for a, b in pairs:
        i, j = columns[[a, b]]
        ia, ib = by_class[a], by_class[b]
        da = scores[ia, i] - scores[ia, j]
        db = scores[ib, i] - scores[ib, j]
        err_a = (da < 0) | ((da == 0) & (i > j))
        err_b = (db > 0) | ((db == 0) & (j > i))
        delta = da[:, None] - db[None, :]
        results[a, b] = dict(
            hard_top1=float(np.r_[preds[ia] == a, preds[ib] == b].mean()),
            binary_error=float(np.r_[err_a, err_b].mean()),
            confusion=float(np.r_[preds[ia] == b, preds[ib] == a].mean()),
            auc=float((delta > 0).mean() + .5 * (delta == 0).mean()),
        )
    return results


def transitions(pred0, pred1, labels, pairs):
    """Macro-average transition probabilities on the same test images in each pair."""
    by_pair = []
    for a, b in pairs:
        keep = (labels == a) | (labels == b)
        y = labels[keep]
        rival = np.where(y == a, b, a)
        def state(pred):
            return np.where(pred[keep] == y, 0, np.where(pred[keep] == rival, 1, 2))
        table = np.bincount(state(pred0) * 3 + state(pred1), minlength=9).reshape(3, 3)
        by_pair.append(table / len(y))
    t = np.mean(by_pair, axis=0)
    return dict(correct_before=t[0].sum(), correct_after=t[:, 0].sum(),
                rival_to_correct=t[1, 0], rival_to_other=t[1, 2],
                correct_to_rival=t[0, 1], other_to_rival=t[2, 1],
                other_before=t[2].sum(), other_after=t[:, 2].sum())


def analyze_seed(folder, cache):
    reference = read(folder / "dg-ce" / "run.json")
    test = np.flatnonzero(~cache.is_train)
    labels = cache.labels[test]
    columns = np.argsort(reference["class_order"])
    variants, counts, schedules, metrics = {}, {}, {}, {}
    for name in GROUPS:
        path = folder / name
        run = read(path / "run.json")
        for key in ("class_order", "stages", "encoder_cache", "device", "split_sizes", "replay_budget_bytes"):
            assert run[key] == reference[key], (name, key)
        m = metrics[name] = read(path / "metrics.json")
        assert m["evaluation_split"] == "test" and m["separation"]["pair_count"] == 25
        counts[name], schedules[name] = events(path, run, m)
        variants[name] = summary(m, counts[name])
    hard = [tuple(p["class_ids"]) for p in metrics["dg-ce"]["separation"]["pairs"]]
    pairs = set(hard)
    for target, (_, control) in COMPARISONS.items():
        assert schedules[target] == schedules[control]
        pairs.update(counts[target])
    scores, predictions = {}, {}
    for name in GROUPS:
        m = metrics[name]
        assert hard == [tuple(p["class_ids"]) for p in m["separation"]["pairs"]]
        pred = predict(folder / name, cache, test, reference)
        predictions[name] = np.argsort(columns)[pred.argmax(1)]
        cpu_accuracy = float(np.mean(predictions[name] == labels))
        variants[name]["cpu_minus_device_top1"] = cpu_accuracy - m["final_accuracy"]
        assert abs(cpu_accuracy - m["final_accuracy"]) < .002
        scores[name] = on_pairs(pred, columns, labels, sorted(pairs))
        recheck = mean_dict([scores[name][p] for p in hard])
        variants[name]["hard_top1"] = recheck["hard_top1"]
        for k in ("binary_error", "confusion", "auc"):
            assert abs(variants[name][k] - recheck[k]) < .002, (name, k, recheck[k], variants[name][k])
    transfer = {}
    matched = {}
    for target, (baseline, control) in COMPARISONS.items():
        selected = list(counts[target])
        transfer[target] = {g: mean_dict([scores[g][p] for p in selected]) for g in (baseline, control, target)}
        matched[target] = {}
        for g in (baseline, control):
            diffs = np.array([scores[target][p]["binary_error"] - scores[g][p]["binary_error"] for p in hard])
            matched[target][g] = dict(improved=int((diffs < 0).sum()), tied=int((diffs == 0).sum()),
                                     worse=int((diffs > 0).sum()))
    flows = {t: transitions(predictions[base], predictions[t], labels, hard)
             for t, (base, _) in COMPARISONS.items()}
    return dict(groups=variants, triggered_test=transfer, hard_pair_counts=matched,
                test_transitions_vs_baseline=flows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    args = p.parse_args()
    cache = FeatureCache(args.cache)
    results = {}
    for seed in args.seeds:
        folder = args.directory / f"seed-{seed}"
        results[seed] = analyze_seed(folder, cache)
        (folder / "summary.json").write_text(json.dumps(results[seed], indent=2, allow_nan=False) + "\n")
        print("Verified", seed, flush=True)
    means = {g: mean_dict([r["groups"][g] for r in results.values()]) for g in GROUPS}
    transfer = {t: {g: mean_dict([r["triggered_test"][t][g] for r in results.values()])
                    for g in (*controls, t)} for t, controls in COMPARISONS.items()}
    data = dict(split="official test", seeds=args.seeds,
                aggregation="Equal weight per seed and per unique pair. Within each seed, training diagnostics are step-weighted. Triggered pairs are exploratory and differ between interventions.",
                means=means, triggered_test=transfer, by_seed=results,
                test_transitions_vs_baseline={
                    t: mean_dict([r["test_transitions_vs_baseline"][t] for r in results.values()])
                    for t in COMPARISONS})
    fields = ("top1", "confusion", "binary_error", "auc", "forgetting")
    print("group", *fields)
    for group, values in means.items():
        print(group, *(f"{values[k]:.2%}" for k in fields))
    (args.directory / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
