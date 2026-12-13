"""Check the paired design, then measure spike participation on held-out images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_correction import BirdClassifier, FeatureCache, read
from run_spikes import VARIANTS
from scn_cp.spikes import read_counts, simulate


def trace(response, events, code, k):
    """Count units blocked before their first spike and later admitted."""
    potential = torch.zeros_like(response)
    seen = torch.zeros_like(response, dtype=torch.bool)
    pending = torch.zeros_like(seen)
    cumulative = []
    for event in events:
        potential = .9 * potential + response / 3.
        seen |= event.bool()
        pending |= (potential >= 1.) & ~seen
        potential -= event
        cumulative.append(seen.sum(1))
    returned = pending & seen
    sent = code > 0
    first_k = torch.zeros_like(seen).scatter_(1, response.topk(k, dim=1).indices, True)
    return {
        "events": events.sum((0, 2)),
        "participating": seen.sum(1),
        "active_per_step": events.sum(2).T,
        "cumulative_units": torch.stack(cumulative, dim=1),
        "blocked_then_fired": returned.sum(1),
        "blocked_then_read": (returned & sent).sum(1),
        "outside_current_topk_fired": (seen & ~first_k).sum(1),
        "outside_current_topk_read": (sent & ~first_k).sum(1),
    }


@torch.inference_mode()
def diagnose(path, cache, config, pairs):
    ck = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    assert ck["model_args"] == config["model_args"] and ck["class_order"] == config["class_order"]
    model = BirdClassifier(**ck["model_args"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    rows = np.flatnonzero(~cache.is_train)
    columns = np.argsort(config["class_order"])
    y = columns[cache.labels[rows]]
    logits, blocks = [], {}
    for start in range(0, len(rows), 32):
        batch = cache.read(rows[start:start+32])
        drive = F.softplus(model.dg_projection(model.descriptors(batch)))
        if model.spike_steps:
            events = simulate(drive, model.spike_steps, model.step_cap)
            code = read_counts(events, drive, model.active_units)
            if model.step_cap:
                assert (events.sum(-1) <= model.step_cap).all()
            stats = trace(drive, events, code, round(model.dg_projection.out_features *
                                                    config["model_args"]["active_fraction"]))
        else:
            code = model.compete(drive)
            stats = {}
        stats["readout_units"] = (code > 0).sum(1)
        assert (stats["readout_units"] <= model.active_units).all()
        logits.append(model.classify(code))
        for key, values in stats.items():
            blocks.setdefault(key, []).append(values)
    blocks = {key: torch.cat(values).numpy() for key, values in blocks.items()}
    summary = {key: values.mean(axis=0).tolist() for key, values in blocks.items()}
    units = blocks["readout_units"]
    summary.update(readout_min=int(units.min()), readout_max=int(units.max()),
                   silent_images=int((units == 0).sum()))
    scores = torch.cat(logits).numpy()
    errors = []
    for a, b in columns[np.asarray(pairs)]:
        mask = (y == a) | (y == b)
        delta = scores[mask, a] - scores[mask, b]
        errors.append(float(np.mean(((delta > 0) | ((delta == 0) & (a < b))) != (y[mask] == a))))
    summary.update(cpu_binary=float(np.mean(errors)), cpu_top1=float(np.mean(scores.argmax(1) == y)))
    return summary


def summarize(path, cache, reference, pairs):
    cfg, m = read(path / "run.json"), read(path / "metrics.json")
    assert cfg["encoder_cache"] == cache.metadata
    for key in ("class_order", "stages", "split_sizes", "encoder_cache", "optimizer",
                "device", "torch_version", "replay_budget_bytes"):
        assert cfg[key] == reference[key], (key, path)
    args = cfg["arguments"]
    for key, val in reference["arguments"].items():
        if key not in ("dg", "output", "cache", "command", "spike_steps", "spike_competition"):
            assert args[key] == val, (key, path)
    assert args.get("discrimination", "off") == "off"
    assert args["correction"] == "off" and args["separation_weight"] == 0
    assert args["epochs"] == 10 and args["replay"] and m["evaluation_split"] == "test"
    assert all(s["epochs_trained"] == 10 and s["stop_reason"] == "fixed_epochs" for s in m["stages"])
    sep, last = m["separation"], m["stages"][-1]
    assert [p["class_ids"] for p in sep["pairs"]] == pairs and len(pairs) == 25
    assert last["replay_samples_after_stage"] == 1000
    summary = diagnose(path, cache, cfg, pairs)
    assert abs(summary["cpu_top1"] - m["final_accuracy"]) < .002
    assert abs(summary["cpu_binary"] - sep["pairwise_error_rate"]) < .002
    summary.update(top1=m["final_accuracy"], old=last["old_accuracy"], new=last["new_accuracy"],
                   stage_top1=m["average_stage_accuracy"], forgetting=m["old_class_forgetting"],
                   confusion=sep["cross_species_confusion_rate"], binary=sep["pairwise_error_rate"],
                   auc=sep["pairwise_auc"], gap=sep["cosine_gap"], seconds=m["elapsed_seconds"],
                   replay_bytes=last["replay_bytes_after_stage"])
    return summary


def contrast(row):
    results = {}
    for key in ("binary", "confusion", "top1", "forgetting", "auc", "gap"):
        def change(first, second):
            return row[second][key] - row[first][key]
        ann = change("analog-free", "analog-topk")
        lif = change("lif-free", "lif-readout")
        results[key] = dict(analog_topk=ann, lif_topk=lif, interaction=lif-ann,
                            step_vs_free=change("lif-free", "lif-step"),
                            both_vs_readout=change("lif-readout", "lif-both"),
                            both_vs_step=change("lif-step", "lif-both"))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--baseline", type=Path, default=Path("runs/dg-correction-20261211"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    args = p.parse_args()
    cache = FeatureCache(args.cache)
    by_seed = {}
    steps = set()
    for seed in args.seeds:
        baseline = args.baseline / f"seed-{seed}"
        reference = read(baseline / "dg-ce/run.json")
        pairs = [p["class_ids"] for p in read(baseline / "dg-ce/metrics.json")["separation"]["pairs"]]
        paths = {"analog-free": baseline / "dense-ce", "analog-topk": baseline / "dg-ce"}
        paths.update({name: args.output / f"seed-{seed}" / name for name in VARIANTS})
        row = {}
        for name, path in paths.items():
            cfg = read(path / "run.json")["arguments"]
            assert cfg["seed"] == seed
            if name in VARIANTS:
                assert (cfg["dg"], cfg["spike_competition"]) == VARIANTS[name]
                steps.add(cfg["spike_steps"])
            else:
                assert cfg["dg"] == (name == "analog-topk") and not cfg.get("spike_steps", 0)
            row[name] = summarize(path, cache, reference, pairs)
            info = row[name]
            print(seed, name, f"top1 {info['top1']:.2%}, binary {info['binary']:.2%}, "
                  f"nonzeros {info['readout_units']:.1f}", flush=True)
        by_seed[seed] = row
    assert len(steps) == 1
    means = {name: {k: np.mean([r[name][k] for r in by_seed.values()], axis=0).tolist()
                    for k in values} for name, values in row.items()}
    result = dict(seeds=args.seeds, steps=steps.pop(), split="test", baseline=str(args.baseline),
                  by_seed=by_seed, means=means, mean_effects=contrast(means),
                  effects_by_seed={s: contrast(r) for s, r in by_seed.items()})
    (args.output / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print("Change in binary error", result["mean_effects"]["binary"])


if __name__ == "__main__":
    main()
