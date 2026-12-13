"""Compare fixed per-image bottom-k memory masks with matched CUB controls."""

import argparse
from pathlib import Path

from run_correction import FeatureCache, add_train_arguments, read, run_training, small_cache
from scn_cp.runtime import resolve_device


GROUPS = {
    "full": ("full", 2, 0.5),
    "random": ("random", 2, 0.5),
    "bottom": ("bottom", 2, 0.5),
    "bottom-no-consolidation": ("bottom", 0, 0.5),
    "random-light": ("random", 2, 0.1),
    "bottom-light": ("bottom", 2, 0.1),
}


def run(cache, dest, device, seed, mode, consolidation_epochs, fraction, *, small=False, dg=True, replay=True):
    options = [
        "--cache", str(cache), "--output", str(dest), "--device", device, "--seed", str(seed),
        "--dg" if dg else "--no-dg", "--replay" if replay else "--no-replay",
        "--no-adaptive-sampling", "--no-adaptive-stopping", "--memory-mask", mode,
        "--memory-drop-fraction", str(fraction), "--consolidation-epochs", str(consolidation_epochs),
    ]
    if small:
        options += ["--base-classes", "4", "--classes-per-stage", "2", "--epochs", "2",
                    "--batch-size", "8", "--replay-mib", "16", "--pair-count", "4", "--evaluate-on", "validation"]
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(options)
    if not dest.exists():
        print(f"=== {dest} ===", flush=True)
        run_training(args)
    cfg = read(dest / "run.json")
    metrics = read(dest / "metrics.json")
    expected = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key != "handler"}
    if (cfg["arguments"] != expected or cfg["device"] != device or not (dest / "model.pt").is_file()
            or cfg["active_units"] != (205 if dg else 2048)):
        raise ValueError(f"Incompatible run at {dest}. Use a new output directory.")
    stages = metrics["stages"]
    if len(stages) != (3 if small else 11) or stages[-1]["seen_classes"] != (8 if small else 200):
        raise ValueError(f"Incomplete class schedule at {dest}")
    for stage in stages:
        phase = stage["memory_consolidation"]
        pool_size = stage["training_pool_size"]
        if (stage["epochs_trained"] != args.epochs or phase["epochs"] != consolidation_epochs
                or stage["replay_bytes_after_stage"] > cfg["replay_budget_bytes"]
                or bool(stage["replay_bytes_after_stage"]) != replay
                or phase["new_train_draws"] != consolidation_epochs * pool_size
                or phase["replay_train_draws"] != (phase["new_train_draws"] if stage["stage"] > 1 and replay else 0)
                or (mode != "full" and (phase["scored_examples"] != pool_size
                                       or phase["dropped_patches_per_example"] != round(256 * fraction)))):
            raise ValueError(f"Memory or training budget mismatch at {dest}, stage {stage['stage']}")
    print(f"Verified {dest}: {metrics['final_accuracy']:.2%} final Top-1", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=list(GROUPS))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    source = FeatureCache(args.cache)
    if len(source.class_names) != 200 or source.num_patches != 256:
        parser.error("Expected the full 200-class CUB cache with 256 patches.")
    device = str(resolve_device(args.device))
    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    cache = smoke / "small-cache"
    small_cache(cache, args.cache)
    for replay in (False, True):
        for dg in (False, True):
            name = ("dg" if dg else "dense") + ("-replay" if replay else "-no-replay")
            run(cache, smoke / name, device, 42, "bottom", 2, 0.5, small=True, dg=dg, replay=replay)
    if not args.smoke_only:
        for seed in args.seeds:
            for name in args.groups:
                run(args.cache, args.output / f"seed-{seed}" / name, device, seed, *GROUPS[name])


if __name__ == "__main__":
    main()
