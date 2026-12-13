"""Run a fixed CUB correction study, starting with a four-way smoke test."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scn_cp.features import FeatureCache
from scn_cp.train import add_train_arguments, run_training
from scn_cp.model import BirdClassifier
from scn_cp.metrics import evaluate
from scn_cp.protocol import make_protocol

# Run targeted variants before their corresponding matched controls.
GROUPS = {
    "dg-ce": ("off", None),
    "dense-ce": ("off", None),
    "dg-projection": ("projection", None),
    "dg-random-projection": ("projection", "dg-projection"),
    "dg-all": ("all", None),
    "dg-random-all": ("all", "dg-all"),
    "dense-projection": ("projection", None),
    "dense-random-projection": ("projection", "dense-projection"),
    "dense-all": ("all", None),
    "dense-random-all": ("all", "dense-all"),
}


def read(path):
    return json.loads(path.read_text())


def small_cache(path, source):
    if path.exists():
        return
    path.mkdir()
    c = FeatureCache(source)
    # The first eight species are used only to exercise the pipeline, not for comparison.
    ids = np.flatnonzero(c.labels < 8)
    meta = dict(c.metadata, class_names=c.class_names[:8], dataset="CUB-200-2011 smoke subset")
    (path / "metadata.json").write_text(json.dumps(meta))
    for name in ("labels", "is_train", "image_ids"):
        np.save(path / (name + ".npy"), getattr(c, name)[ids])
    np.save(path / "tokens.npy", c.read(ids).numpy())


def crosscheck(cache, dest, cfg, m):
    """Detect transfer errors by re-reading the final checkpoint with CPU evaluation."""
    c = FeatureCache(cache)
    args = cfg["arguments"]
    p = make_protocol(c.labels, c.is_train, args["base_classes"], args["classes_per_stage"],
                      args["validation_fraction"], args["seed"])
    rows = p.validation_indices if args["evaluate_on"] == "validation" else p.test_indices
    state = torch.load(dest / "model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**state["model_args"])
    model.load_state_dict(state["model_state_dict"])
    acc = evaluate(model, c, rows, p.class_to_column, len(p.class_order), torch.device("cpu"),
                   args["batch_size"], m["stages"][-1]["first_new_column"])["accuracy"]
    check = {"cpu_top1": acc, "training_device_top1": m["final_accuracy"], "count": len(rows)}
    (dest / "crosscheck.json").write_text(json.dumps(check, indent=2) + "\n")
    # Small numeric differences in nearly tied outputs may change individual predictions.
    if abs(acc - m["final_accuracy"]) > max(.002, 1.01 / len(rows)):
        raise RuntimeError(f"Device check failed for {dest}: {check}")


def run(cache, dest, device, seed, group, small=False, replay=True):
    scope, control = GROUPS[group]
    options = ["--cache", str(cache), "--output", str(dest), "--device", device, "--seed", str(seed),
               "--no-adaptive-sampling", "--no-adaptive-stopping", "--correction", scope,
               "--dg" if group.startswith("dg-") else "--no-dg", "--replay" if replay else "--no-replay"]
    if control:
        options.extend(["--random-control-from", str(dest.parent / control)])
    if small:
        options += ["--base-classes", "4", "--classes-per-stage", "2", "--epochs", "3",
                    "--batch-size", "8", "--replay-mib", "16", "--pair-count", "4",
                    "--evaluate-on", "validation"]
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(options)
    if not (dest / "metrics.json").exists():
        print(f"=== {dest} ===", flush=True)
        run_training(args)
    cfg = read(dest / "run.json")
    m = read(dest / "metrics.json")
    for key, v in vars(args).items():
        expected = str(v.resolve()) if isinstance(v, Path) else v
        if key != "handler":
            assert cfg["arguments"][key] == expected, (dest, key)
    assert cfg["device"] == device and cfg["active_units"] == (205 if args.dg else 2048)
    assert len(m['stages']) == (3 if small else 11)
    assert m["separation"]["pair_count"] == args.pair_count
    assert (dest / 'model.pt').is_file()
    if device != "cpu":
        crosscheck(cache, dest, cfg, m)
    stats = [ep for s in m["stages"] for ep in s.get("epoch_correction", ())]
    assert all(s["replay_bytes_after_stage"] <= cfg["replay_budget_bytes"] for s in m["stages"])
    if scope != "off":
        assert sum(e["steps"] for e in stats) > 0
        assert all(s["epoch_correction"][0]["steps"] == 0 for s in m["stages"])
        assert all(e["draws"] == 8 * e["steps"] for e in stats)
        if not replay:
            assert not any(e["replay_draws"] for e in stats)
        if control:
            ref = read(dest.parent / control / "metrics.json")
            ref_stats = [e for s in ref["stages"] for e in s["epoch_correction"]]
            assert [(e["steps"], e["replay_draws"]) for e in stats] == [
                (e["steps"], e["replay_draws"]) for e in ref_stats]
    print(f"Verified {dest}: {m['final_accuracy']:.2%} Top-1, "
          f"{sum(e['steps'] for e in stats)} extra steps, {m['elapsed_seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mini = args.output / "small-cache"
    small_cache(mini, args.cache)
    for replay in (True, False):
        base = args.output / ("smoke-replay" if replay else "smoke-no-replay")
        for group in ("dg-projection", "dense-projection", "dg-all", "dg-random-all"):
            run(mini, base / group, args.device, 42, group, small=True, replay=replay)
    if not args.smoke_only:
        for seed in args.seeds:
            for group in GROUPS:
                run(args.cache, args.output / f"seed-{seed}" / group, args.device, seed, group)


if __name__ == "__main__":
    main()
