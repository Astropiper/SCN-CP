"""Train three alternatives to the fused DINOv2 classifier on fixed CUB splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_baselines import configuration, run_training, small_cache
from summarize_baselines import GROUPS, read
from scn_cp.features import FeatureCache
from scn_cp.model import DESCRIPTOR_SOURCES


SEEDS = (42, 73)
ABLATIONS = DESCRIPTOR_SOURCES[1:]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    return parser


def location(args, seed, group, source):
    if source == "full":
        return args.baseline / f"seed-{seed}" / group
    return args.output / f"seed-{seed}" / group / source


def check_or_train(cache, dest, seed, group, source, small=False):
    mode, kind = group.split("-")
    classes = 8 if small else 200
    cfg = configuration(cache, dest, "cpu", seed, classes, mode, kind == "dg", small)
    if source != "full":
        cfg.descriptor_source = source
    if not dest.exists():
        if source == "full":
            raise FileNotFoundError(f"Missing full-descriptor reference at {dest}")
        print(f"Training {dest}", flush=True)
        run_training(cfg)

    run = read(dest / "run.json")
    metrics = read(dest / "metrics.json")
    expected = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(cfg).items() if key not in {"handler", "output"}}
    saved = {key: value for key, value in run["arguments"].items() if key not in {"command", "output"}}
    stages = metrics["stages"]
    if (saved != expected or run["device"] != "cpu"
            or run["model_args"].get("descriptor_source", "full") != source
            or run["active_units"] != (205 if kind == "dg" else 2048)
            or not (dest / "model.pt").is_file()
            or metrics["evaluation_split"] != cfg.evaluate_on
            or metrics["separation"]["pair_count"] != cfg.pair_count
            or stages[-1]["seen_classes"] != classes
            or len(stages) != (3 if small else 1 if mode == "joint" else 11)
            or any(stage["epochs_trained"] != cfg.epochs or stage["stop_reason"] != "fixed_epochs"
                   or bool(stage["replay_bytes_after_stage"]) != cfg.replay for stage in stages)):
        raise ValueError(f"Unmatched or incomplete run at {dest}")
    return run, metrics


def train_seed(args, seed):
    for group in GROUPS:
        for source in ABLATIONS:
            check_or_train(args.cache, location(args, seed, group, source), seed, group, source)


def main():
    parser = arguments()
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    if len(cache.class_names) != 200 or cache.feature_dim != 768 or cache.num_patches != 256:
        parser.error("Expected the frozen 200-class CUB cache (768 channels, 256 spatial tokens).")
    if not args.smoke_only:
        for seed in SEEDS:
            for group in GROUPS:
                run, _ = check_or_train(args.cache, location(args, seed, group, "full"), seed, group, "full")
                if run["encoder_cache"] != cache.metadata:
                    raise ValueError(f"Baseline feature cache mismatch for seed {seed}, {group}")

    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    mini = smoke / "small-cache"
    small_cache(mini, args.cache)
    for source in ABLATIONS:
        for mode in ("replay", "no_replay"):
            for kind in ("dense", "dg"):
                group = f"{mode}-{kind}"
                check_or_train(mini, smoke / source / group, 42, group, source, small=True)
    if not args.smoke_only:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(train_seed, args, seed) for seed in SEEDS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
