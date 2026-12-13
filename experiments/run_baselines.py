"""Run matched joint and class-incremental controls on the same frozen cache."""

import argparse
from pathlib import Path

from run_correction import FeatureCache, add_train_arguments, read, run_training, small_cache
from scn_cp.runtime import resolve_device
from summarize_baselines import MODES, report


def configuration(cache, dest, device, seed, classes, mode, dg, small, patch_only=False):
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    base = classes if mode == "joint" else (4 if small else 100)
    options = [
        "--cache", str(cache), "--output", str(dest), "--device", device, "--seed", str(seed),
        "--base-classes", str(base), "--classes-per-stage", "2" if small else "10",
        "--dg" if dg else "--no-dg", "--replay" if mode == "replay" else "--no-replay",
        "--no-adaptive-sampling", "--no-adaptive-stopping",
        "--epochs", "2" if small else "10", "--batch-size", "8" if small else "32",
        "--pair-count", "4" if small else "25", "--replay-mib", "16" if small else "376.5",
        "--evaluate-on", "validation" if small else "test",
    ]
    if patch_only:
        options += ["--descriptor-source", "patch-only", "--pair-feature", "patch-mean"]
    return parser.parse_args(options)


def run_suite(cache, folder, device, seeds, small=False, patch_only=False, modes=MODES):
    source = FeatureCache(cache)
    classes = len(source.class_names)
    for seed in seeds:
        reference = None
        for mode in modes:
            for dg in (False, True):
                name = mode + ("-dg" if dg else "-dense")
                dest = folder / f"seed-{seed}" / name
                args = configuration(cache, dest, device, seed, classes, mode, dg, small, patch_only)
                if not dest.exists():
                    print(f"=== {dest} ===", flush=True)
                    run_training(args)
                cfg = read(dest / "run.json")
                expected = {k: str(v.resolve()) if isinstance(v, Path) else v
                            for k, v in vars(args).items() if k != "handler"}
                if (cfg["arguments"] != expected or cfg["encoder_cache"] != source.metadata
                        or cfg["device"] != device or not (dest / "model.pt").is_file()):
                    raise ValueError(f"Incompatible or incomplete run at {dest}. Use a new output directory.")
                m = read(dest / "metrics.json")
                stages = m["stages"]
                match = (cfg["trainable_parameters"], cfg["class_order"], cfg["split_sha256"],
                         cfg["optimizer"], cfg["torch_version"], [p["class_ids"] for p in m["separation"]["pairs"]])
                if reference is None:
                    reference = match
                if (match != reference or cfg["active_units"] != (205 if dg else 2048)
                        or len(stages) != (1 if mode == "joint" else 3 if small else 11)
                        or stages[-1]["seen_classes"] != classes
                        or m["separation"]["pair_count"] != args.pair_count
                        or (m["old_class_forgetting"] is None) != (mode == "joint")
                        or any(s["epochs_trained"] != args.epochs or s["stop_reason"] != "fixed_epochs"
                               or s["replay_bytes_after_stage"] > cfg["replay_budget_bytes"]
                               or bool(s["replay_bytes_after_stage"]) != args.replay for s in stages)):
                    raise ValueError(f"Baseline protocol mismatch at {dest}")
                if patch_only and (m["separation"].get("pair_feature") != "patch-mean" or any(
                        s["new_train_draws"] != s["training_pool_size"] * args.epochs
                        or s["replay_train_draws"] != (s["new_train_draws"] if s["replay_samples_before_stage"] else 0)
                        for s in stages)):
                    raise ValueError(f"Patch-only pair feature or 1:1 replay mismatch at {dest}")
                print(f"Verified {name}  Top-1 {m['final_accuracy']:.2%}  "
                      f"pair error {m['separation']['pairwise_error_rate']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--patch-only", action="store_true")
    parser.add_argument("--replay-only", action="store_true", help="Run only the two fixed replay controls on full CUB.")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    if len(FeatureCache(args.cache).class_names) != 200:
        parser.error("Expected the full 200-class CUB cache.")
    device = str(resolve_device(args.device))
    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    small_cache(smoke / "small-cache", args.cache)
    run_suite(smoke / "small-cache", smoke, device, [42], small=True, patch_only=args.patch_only)
    if not args.smoke_only:
        modes = ("replay",) if args.replay_only else MODES
        run_suite(args.cache, args.output, device, args.seeds, patch_only=args.patch_only, modes=modes)

    if args.smoke_only or not args.replay_only:
        report(smoke if args.smoke_only else args.output, [42] if args.smoke_only else args.seeds)


if __name__ == "__main__":
    main()
