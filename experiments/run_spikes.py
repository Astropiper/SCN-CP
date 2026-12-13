"""Paired analog vs. LIF study with and without explicit Top-k competition."""
import argparse
from pathlib import Path

from run_correction import add_train_arguments, crosscheck, read, run_training, small_cache


VARIANTS = {
    "lif-free": (False, "readout"),
    "lif-readout": (True, "readout"),
    "lif-step": (True, "step"),
    "lif-both": (True, "both"),
}


def run(args, name, seed, small=False, replay=True):
    dg, mode = VARIANTS[name]
    group = ("smoke-replay" if replay else "smoke-no-replay") if small else f"seed-{seed}"
    dest = args.output / group / name
    cache = args.output / "small-cache" if small else args.cache
    opts = ["--cache", str(cache), "--output", str(dest), "--device", args.device,
            "--seed", str(seed), "--spike-steps", str(args.steps), "--spike-competition", mode,
            "--dg" if dg else "--no-dg", "--replay" if replay else "--no-replay",
            "--no-adaptive-sampling", "--no-adaptive-stopping"]
    if small:
        opts += ["--base-classes", "4", "--classes-per-stage", "2", "--epochs", "2",
                 "--batch-size", "8", "--replay-mib", "16", "--pair-count", "4",
                 "--evaluate-on", "validation"]
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    cfg = parser.parse_args(opts)
    if not (dest / "metrics.json").exists():
        print(f"Starting {dest}", flush=True)
        run_training(cfg)
    run_info = read(dest / "run.json")
    for key, value in vars(cfg).items():
        if key != "handler":
            expected = str(value.resolve()) if isinstance(value, Path) else value
            assert run_info["arguments"][key] == expected, (key, dest)
    m = read(dest / "metrics.json")
    assert run_info["device"] == args.device
    assert run_info["active_units"] == (205 if dg and mode != "step" else 2048)
    assert len(m["stages"]) == (3 if small else 11)
    assert m["separation"]["pair_count"] == cfg.pair_count
    for s in m["stages"]:
        assert s["replay_bytes_after_stage"] <= run_info["replay_budget_bytes"]
        assert s["epochs_trained"] == cfg.epochs and s["stop_reason"] == "fixed_epochs"
    if not (dest / "crosscheck.json").exists():
        crosscheck(cache, dest, run_info, m)
    check = read(dest / "crosscheck.json")
    assert abs(check["cpu_top1"] - m["final_accuracy"]) <= max(.002, 1.01 / check["count"])
    print(f"Verified {dest}  Top-1 {m['final_accuracy']:.2%}  "
          f"binary {m['separation']['pairwise_error_rate']:.2%}  {m['elapsed_seconds']:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    small_cache(args.output / "small-cache", args.cache)
    for replay in (True, False):
        for name in VARIANTS:
            run(args, name, 42, small=True, replay=replay)
    if not args.smoke_only:
        for seed in args.seeds:
            for name in VARIANTS:
                run(args, name, seed)


if __name__ == "__main__":
    main()
