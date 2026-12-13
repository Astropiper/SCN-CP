"""Joint CUB capacity sweep. Keep the original 2048-wide runs as anchors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_baselines import configuration, run_training, small_cache
from run_cls import FeatureCache, fit, prepare, read, reference

WIDTHS = (64, 128, 256, 512, 1024, 2048)
SEEDS = (42, 73)


def params(w):
    # 768->128, four queries and LayerNorm; then 640->w and w->200 cosine head.
    return 100224 + 841 * w


def hidden(w):
    return round((params(w) - 200) / 969)


def local(cache, dest, seed, w, dg, mode="joint", smoke=False):
    args = configuration(cache, dest, "cpu", seed, 8 if smoke else 200, mode, dg, smoke)
    args.dg_width = w
    if not dest.exists():
        print(f"Training {dest}", flush=True)
        run_training(args)
    cfg = read(dest / "run.json")
    m = read(dest / "metrics.json")
    expected = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "handler"}
    if (cfg["arguments"] != expected or cfg["active_units"] != (round(w * .1) if dg else w)
            or not (dest / "model.pt").is_file() or len(m["stages"]) != (3 if smoke else 1)
            or any(bool(s["replay_bytes_after_stage"]) != args.replay or s["epochs_trained"] != args.epochs
                   for s in m["stages"])):
        raise ValueError(f"Incompatible run in {dest}")
    print(f"Verified {dest}: {m['final_accuracy']:.2%}", flush=True)


def train_seed(args, seed):
    data = prepare(FeatureCache(args.cache), seed)
    meta = data[0]
    for kind in ("dense", "dg"):
        reference(args.baseline / f"seed-{seed}" / f"joint-{kind}", meta, kind == "dg")
    for w in WIDTHS[:-1]:
        folder = args.output / f"seed-{seed}" / str(w)
        if not (folder / "mlp").exists():
            fit(folder / "mlp", "mlp", dict(meta, matched_width=w), *data[1:], width=hidden(w))
        for kind in ("dense", "dg"):
            local(args.cache, folder / kind, seed, w, kind == "dg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    mini = smoke / "small-cache"
    small_cache(mini, args.cache)
    for mode in ("replay", "no-replay"):
        for dg in (True, False):
            local(mini, smoke / mode / ("dg" if dg else "dense"), 42, 64, dg, mode, True)
    if not (smoke / "mlp").exists():
        fit(smoke / "mlp", "mlp", *prepare(FeatureCache(mini), 42, True), width=hidden(64))
    if not args.smoke_only:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(train_seed, args, seed) for seed in SEEDS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
