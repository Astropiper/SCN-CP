"""Verify frozen-head checkpoints using the original image-to-score evaluation path."""
import argparse
from pathlib import Path

import torch

from refit_heads import BirdClassifier, FeatureCache, make_protocol, read, write
from scn_cp.metrics import evaluate, evaluate_separation


def check(folder, cache):
    run, report = read(folder/"run.json"), read(folder/"metrics.json")
    source = Path(run["source"])
    cfg = read(source/"run.json")["arguments"]
    original = torch.load(source/"model.pt", map_location="cpu", weights_only=True)
    p = make_protocol(cache.labels, cache.is_train, cfg["base_classes"], cfg["classes_per_stage"],
                      cfg["validation_fraction"], run["seed"])
    assert report["evaluation_split"] == "test"
    device = torch.device("cpu")
    results = {}
    for mode in ("warm", "fresh"):
        checkpoint = torch.load(folder/(mode+".pt"), map_location="cpu", weights_only=True)
        assert checkpoint["class_order"] == p.class_order.tolist() and checkpoint["encoder_cache"] == cache.metadata
        model = BirdClassifier(**checkpoint["model_args"])
        model.load_state_dict(checkpoint["model_state_dict"])
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, original["model_state_dict"][name]) == (name != "class_weights")
        acc = evaluate(model, cache, p.test_indices, p.class_to_column, len(p.class_order), device,
                       32, len(p.class_order)-len(p.stages[-1]))
        sep = evaluate_separation(model, cache, p.validation_indices, p.test_indices, p.class_to_column,
                                  device, 32, cfg["pair_count"], cfg.get("pair_feature", "cls"))
        assert [v["class_ids"] for v in sep["pairs"]] == run["pairs"]
        assert acc["class_accuracy"] == report["results"][mode]["class_accuracy"]
        results[mode] = dict(top1=acc["accuracy"], old=acc["old_accuracy"], new=acc["new_accuracy"],
                             binary=sep["pairwise_error_rate"], confusion=sep["cross_species_confusion_rate"],
                             auc=sep["pairwise_auc"])
        for k,v in results[mode].items():
            assert abs(v-report["results"][mode]["scores"][k]) < 1e-10
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    args = parser.parse_args()
    data = FeatureCache(args.cache)
    summary = read(args.folder/"summary.json")
    checks = {}
    for seed in summary["seeds"]:
        for name in summary["by_seed"][str(seed)]["execution"]:
            key = f"seed-{seed}/{name}"
            checks[key] = check(args.folder/key,data)
            print("Verified", key, flush=True)
    write(args.folder/"crosscheck.json", checks)
