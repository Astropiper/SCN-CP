"""Run the seven matched error-refinement variants on both DG and dense codes."""
import argparse
from pathlib import Path

from run_correction import FeatureCache, add_train_arguments, read, run_training, small_cache
from scn_cp.pairwise import VARIANTS, settings


def trial(cache, folder, seed, arch, variant, replay=True, smoke=False, patch_only=False):
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    options = ["--cache", str(cache), "--output", str(folder), "--seed", str(seed), "--device", "cpu",
               "--no-adaptive-sampling", "--no-adaptive-stopping", "--pair-refinement", variant,
               "--dg" if arch == "dg" else "--no-dg", "--replay" if replay else "--no-replay"]
    if smoke:
        options += ["--base-classes", "4", "--classes-per-stage", "2", "--epochs", "2", "--batch-size", "8",
                    "--replay-mib", "16", "--pair-count", "4", "--evaluate-on", "validation"]
    if patch_only:
        options += ["--descriptor-source", "patch-only", "--pair-feature", "patch-mean"]
    config = parser.parse_args(options)
    if not folder.exists():
        print(f"Starting {folder}", flush=True)
        run_training(config)
    run, metrics = read(folder/"run.json"), read(folder/"metrics.json")
    expected = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(config).items() if k != "handler"}
    if (run["arguments"] != expected or run["encoder_cache"] != FeatureCache(cache).metadata
            or run["pair_refinement"] != dict(variant=variant, **settings(variant))
            or not (folder/"model.pt").exists()):
        raise ValueError(f"Run mismatch: {folder}")
    assert len(metrics["stages"]) == (3 if smoke else 11)
    assert metrics["separation"]["pair_count"] == config.pair_count
    steps = 0
    for s in metrics["stages"]:
        p = s["pair_refinement"]
        assert p["pool_size"] == s["training_pool_size"] + s["replay_samples_before_stage"]
        assert s["replay_bytes_after_stage"] <= run["replay_budget_bytes"]
        assert p["steps"] == 40 or (smoke and not p["events"])
        assert p["draws"] == p["steps"] * 8 * (1+VARIANTS[variant].k)
        assert replay or p["replay_draws"] == 0
        assert all(e["a"] != e["b"] and len(set(e["rows"])) == len(e["rows"]) for e in p["events"])
        steps += p["steps"]
    assert steps > 0
    print(f"Verified {folder} steps={steps} top1={metrics['final_accuracy']:.4f} "
          f"binary={metrics['separation']['pairwise_error_rate']:.4f} sec={metrics['elapsed_seconds']:.1f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list("EFDBACG"))
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--patch-only", action="store_true")
    args = p.parse_args()
    root = args.output / "smoke"
    root.mkdir(parents=True, exist_ok=True)
    small_cache(root/"cache", args.cache)
    for replay in (True, False):
        for arch in ("dg", "dense"):
            name = arch + ("-replay" if replay else "-no-replay")
            trial(root/"cache", root/name, 42, arch, "E", replay, True, patch_only=args.patch_only)
    if not args.smoke_only:
        for seed in args.seeds:
            for variant in args.variants:
                for arch in ("dg", "dense"):
                    trial(args.cache, args.output/f"seed-{seed}"/f"{arch}-{variant}", seed, arch, variant,
                          patch_only=args.patch_only)


if __name__ == "__main__":
    main()
