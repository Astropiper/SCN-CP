"""Rebuild the matched baseline report from run.json and metrics.json, without training."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import fmean

MODES = ("joint", "replay")
GROUPS = [f"{mode}-{kind}" for mode in MODES for kind in ("dense", "dg")]
CONTRASTS = {
    **{f"dg_in_{mode}": (f"{mode}-dg", f"{mode}-dense") for mode in MODES},
    **{f"replay_vs_joint_{kind}": (f"replay-{kind}", f"joint-{kind}") for kind in ("dense", "dg")},
}
SCORES = ("top1", "old", "new", "forgetting", "binary", "confusion", "auc", "gap", "stage_top1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(metrics):
    stages = metrics["stages"]
    last, sep = stages[-1], metrics["separation"]
    incremental = len(stages) > 1
    return {
        "top1": metrics["final_accuracy"],
        "old": last["old_accuracy"] if incremental else None,
        "new": last["new_accuracy"] if incremental else None,
        "forgetting": metrics["old_class_forgetting"] if incremental else None,
        "stage_top1": metrics["average_stage_accuracy"] if incremental else None,
        "binary": sep["pairwise_error_rate"], "confusion": sep["cross_species_confusion_rate"],
        "auc": sep["pairwise_auc"], "gap": sep["cosine_gap"],
    }


def extract(cfg, metrics):
    stages, args = metrics["stages"], cfg["arguments"]
    # Each fixed batch adds an equal number of replay records when the buffer is nonempty.
    return {
        **scores(metrics),
        "parameters": cfg["trainable_parameters"], "active_units": cfg["active_units"],
        "steps": sum(ceil(s["training_pool_size"] / args["batch_size"]) * s["epochs_trained"] for s in stages),
        "new_draws": sum(s["training_pool_size"] * s["epochs_trained"] for s in stages),
        "replay_draws": sum(s["training_pool_size"] * s["epochs_trained"] for s in stages
                            if s["replay_samples_before_stage"]),
        "replay_bytes": stages[-1]["replay_bytes_after_stage"],
    }


def difference(after, before):
    return {k: after[k] - before[k] if after[k] is not None and before[k] is not None else None
            for k in SCORES}


def means(rows):
    return {key: fmean(r[key] for r in rows) if rows[0][key] is not None else None for key in rows[0]}


def pairing(cfg, metrics):
    shared = {k: cfg[k] for k in ("encoder_cache", "class_order", "split_sha256", "split_sizes",
                                   "optimizer", "trainable_parameters", "device", "torch_version")}
    shared["arguments"] = {k: v for k, v in cfg["arguments"].items()
                           if k not in {"output", "command", "base_classes", "dg", "replay"}}
    shared["pairs"] = [pair["class_ids"] for pair in metrics["separation"]["pairs"]]
    shared["split"] = metrics["evaluation_split"]
    return shared


def collect(folder, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    records, effects, traces = {}, {}, {}
    common = None
    for seed in seeds:
        row, curves = {}, {}
        reference = None
        for name in GROUPS:
            dest = folder / f"seed-{seed}" / name
            cfg, m = read(dest / "run.json"), read(dest / "metrics.json")
            args, stages = cfg["arguments"], m["stages"]
            mode, kind = name.split("-")
            key = pairing(cfg, m)
            if reference is None:
                reference = key
            if key != reference or args["seed"] != seed:
                raise ValueError(f"Unmatched parameters, data, training or pairs at {dest}")
            if (args["dg"] != (kind == "dg") or args["replay"] != (mode == "replay")
                    or (len(stages) == 1) != (mode == "joint")
                    or args["adaptive_sampling"] or args["adaptive_stopping"]
                    or args["correction"] != "off" or args["discrimination"] != "off"
                    or args["separation_weight"] or args["spike_steps"]
                    or [s["new_classes"] for s in stages] != cfg["stages"]
                    or [c for group in cfg["stages"] for c in group] != cfg["class_order"]
                    or any(s["epochs_trained"] != args["epochs"] for s in stages)
                    or len(key["pairs"]) != args["pair_count"] or not key["pairs"]
                    or stages[-1]["seen_classes"] != len(cfg["class_order"])):
                raise ValueError(f"Unexpected baseline configuration at {dest}")
            row[name] = extract(cfg, m)
            if mode != "joint":
                curves[name] = [{k: s[k] for k in ("seen_classes", "accuracy", "old_accuracy", "new_accuracy")}
                                for s in stages]
        counts = [s["seen_classes"] for s in curves["replay-dense"]]
        if any([s["seen_classes"] for s in series] != counts for series in curves.values()):
            raise ValueError("Mismatched incremental schedules")
        settings = {k: v for k, v in key.items() if k not in {"class_order", "split_sha256", "pairs"}}
        settings["arguments"] = {k: v for k, v in settings["arguments"].items() if k != "seed"}
        settings["seen_classes"] = counts
        if common is None:
            common = settings
        if common != settings:
            raise ValueError("Mismatched settings across seeds")
        records[seed], traces[seed] = row, curves
        effects[seed] = {key: difference(row[a], row[b]) for key, (a, b) in CONTRASTS.items()}
    return {
        "seeds": seeds, "settings": common, "runs": records, "curves": traces,
        "means": {name: means([r[name] for r in records.values()]) for name in GROUPS},
        "contrasts_after_minus_before": CONTRASTS, "paired_effects": effects,
        "mean_effects": {key: means([e[key] for e in effects.values()]) for key in CONTRASTS},
    }


def report(folder, seeds):
    from plot_baselines import plot
    summary = collect(folder, seeds)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
                                         + "\n", encoding="utf-8")
    plot(folder, summary)
    print(f"Saved summary.json, comparison.png and stages.png to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    seeds = args.seeds or sorted(int(p.name[5:]) for p in args.folder.glob("seed-*") if p.is_dir())
    report(args.folder, seeds)
