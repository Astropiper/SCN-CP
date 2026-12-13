"""Matched fixed warm-up and bounded discrimination runs on cached CUB tokens."""
import argparse
from pathlib import Path

from run_correction import add_train_arguments, run_training, crosscheck, read, small_cache


def run(args, name, seed, small=False, replay=True):
    arch, mode = name.split("-")
    folder = args.output / (("smoke-replay" if replay else "smoke-no-replay") if small else f"seed-{seed}") / name
    cache = args.output / "small-cache" if small else args.cache
    opts = ["--cache", str(cache), "--output", str(folder), "--device", args.device, "--seed", str(seed),
            "--no-adaptive-sampling", "--no-adaptive-stopping", "--discrimination", mode,
            "--replay" if replay else "--no-replay", "--dg" if arch == "dg" else "--no-dg"]
    if small:
        opts.extend(["--base-classes","4","--classes-per-stage","2","--epochs","2","--batch-size","8",
                     "--replay-mib","16","--pair-count","4","--discrimination-rounds","3",
                     "--discrimination-pairs","4","--discrimination-error","0","--evaluate-on","validation"])
    if args.patch_only:
        opts.extend(["--descriptor-source", "patch-only", "--pair-feature", "patch-mean"])
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    config = parser.parse_args(opts)
    if not (folder / "metrics.json").exists():
        print("Starting", folder, flush=True)
        run_training(config)
    run_info = read(folder / "run.json")
    for key, val in vars(config).items():
        if key != "handler":
            assert run_info["arguments"][key] == (str(val.resolve()) if isinstance(val, Path) else val)
    metrics = read(folder / "metrics.json")
    assert run_info["device"] == args.device
    assert run_info["active_units"] == (205 if arch == "dg" else 2048)
    phases = [s["discrimination"] for s in metrics["stages"]]
    for phase, stage in zip(phases, metrics["stages"]):
        assert phase["selected_round"] <= len(phase["rounds"]) <= config.discrimination_rounds
        if "available_samples" in phase:
            assert sum(phase["available_samples"][:stage["first_new_column"]]) == stage["replay_samples_before_stage"]
        assert stage["replay_bytes_after_stage"] <= run_info["replay_budget_bytes"]
    if not (folder / 'crosscheck.json').exists():
        crosscheck(cache, folder, run_info, metrics)
    print("Verified", folder, "rounds", sum(len(p["rounds"]) for p in phases),
          "selected", sum(p["selected_round"] for p in phases), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="mps")
    p.add_argument("--seeds", type=int, nargs="+", default=[42,73])
    variants = [f"{arch}-{mode}" for arch in ("dg", "dense") for mode in ("ce", "rare", "group")]
    p.add_argument("--models", choices=variants, nargs="+", default=variants)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--patch-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    small_cache(args.output / "small-cache", args.cache)
    for replay in (True, False):
        for name in ("dg-group", "dense-group"):
            run(args, name, 42, small=True, replay=replay)
    if not args.smoke_only:
        for seed in args.seeds:
            for name in args.models:
                run(args, name, seed)


if __name__ == "__main__":
    main()
