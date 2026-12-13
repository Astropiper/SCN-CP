"""Fixed-width Top-k ablation. Evaluate new runs on validation until selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_baselines import configuration, run_training, small_cache
from run_capacity import SEEDS
from run_cls import FeatureCache, read

WIDTH = 2048
RATES = (5, 10, 20, 40, 60, 100)
ANCHORS = {10: "joint-dg", 100: "joint-dense"}


def active(rate):
    return round(WIDTH * rate / 100)


def location(args, seed, rate):
    if rate in ANCHORS:
        return args.baseline / f"seed-{seed}" / ANCHORS[rate]
    return args.output / f"seed-{seed}" / f"k-{active(rate)}"


def check_or_train(cache, path, seed, rate, mode="joint"):
    smoke = mode != "joint"
    cfg = configuration(cache, path, "cpu", seed, 8 if smoke else 200, mode, rate != 100, smoke)
    cfg.dg_width = WIDTH
    cfg.active_fraction = rate / 100
    cfg.evaluate_on = "validation"
    if not path.exists():
        print(f"Training {path}", flush=True)
        run_training(cfg)
    run = read(path / "run.json")
    metrics = read(path / "metrics.json")
    expected = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(cfg).items() if k != "handler"}
    if (run["arguments"] != expected or run["active_units"] != active(rate)
            or run["encoder_cache"] != FeatureCache(cache).metadata or not (path / "model.pt").is_file()
            or len(metrics["stages"]) != (3 if smoke else 1)
            or any(s["epochs_trained"] != cfg.epochs or bool(s["replay_bytes_after_stage"]) != cfg.replay
                   for s in metrics["stages"])):
        raise ValueError(f"Protocol mismatch at {path}")
    print(f"Verified {path}, k={active(rate)}", flush=True)


def train_seed(args, seed):
    for rate in RATES:
        if rate not in ANCHORS:
            check_or_train(args.cache, location(args, seed, rate), seed, rate)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main():
    parser = arguments()
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    if len(cache.class_names) != 200 or cache.feature_dim != 768:
        parser.error("Expected 200 CUB classes and 768-dimensional features.")
    if not args.smoke_only:
        for seed in SEEDS:
            for rate in ANCHORS:
                path = location(args, seed, rate)
                cfg = read(path / "run.json")
                if (cfg["encoder_cache"] != cache.metadata or cfg["active_units"] != active(rate)
                        or not (path / "model.pt").is_file()):
                    raise ValueError(f"Invalid baseline at {path}")
    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    mini = smoke / "small-cache"
    small_cache(mini, args.cache)
    for mode in ("replay", "no-replay"):
        for rate in (5, 100):
            check_or_train(mini, smoke / mode / f"k-{active(rate)}", 42, rate, mode)
    if not args.smoke_only:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(train_seed, args, seed) for seed in SEEDS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
