"""Recompute each final head's metrics via the project's independent evaluation path."""
import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate_boundary import (CONFIRM, DEVELOP, MAIN, PROBES, BirdClassifier, FeatureCache,
                               TrainingRows, folds, read, write)
from scn_cp.metrics import evaluate, evaluate_separation


def verify(cache, root, seed, baseline, refit):
    folder = root/f"seed-{seed}"
    run = read(folder/"run.json")
    p = TrainingRows(cache, seed, False).protocol
    assert run["class_order"] == p.class_order.tolist()
    pair_feature = run.get("pair_feature", "cls")
    plan = folds(cache,p,seed,pair_feature)
    assert plan == read(folder/"folds.json")
    device = torch.device("cpu")
    indices = p.validation_indices if seed in DEVELOP else p.test_indices
    checks = {}
    for name in MAIN + (PROBES if seed in DEVELOP else ()):
        path = folder/name
        saved = read(path/"evaluation.json")
        model = BirdClassifier(200, dg=not name.startswith(("dense","switch")),
                               descriptor_source=run["model"]["descriptor_source"]).eval()
        for head, file in (("original","stage-11.pt"),("fresh","fresh.pt")):
            key = name + "/" + head
            state = torch.load(path/file, weights_only=True)
            model.load_state_dict(state)
            target = saved["stages"][-1] if head == "original" else saved["fresh"]
            acc = evaluate(model,cache,indices,p.class_to_column,200,device,32,190)
            assert acc["class_accuracy"] == target["class_accuracy"]
            assert (acc["accuracy"],acc["old_accuracy"],acc["new_accuracy"]) == (
                target["top1"],target["old"],target["new"])
            entries = []
            for fold, report in zip(plan, target["folds"], strict=True):
                sep = evaluate_separation(model,cache,np.array(fold["selection"]),np.array(fold["scored"]),
                                          p.class_to_column,device,32,25,pair_feature)
                assert [pair["class_ids"] for pair in sep["pairs"]] == fold["pairs"]
                for pair, row in zip(sep["pairs"],report["details"],strict=True):
                    assert pair["class_ids"] == row["pair"]
                    for a,b in (("binary_error","pairwise_error_rate"),("auc","pairwise_auc"),
                                ("confusion","cross_species_confusion_rate")):
                        assert abs(pair[b]-row[head][a]) < 1e-10, (key,a,pair,row)
                if head == "original":
                    assert abs(sep["cosine_gap"]-report["scores"]["gap"]) < 1e-5
                    if model.active_units == 205:
                        for a in ("within","between"):
                            assert abs(sep[a+"_support_overlap"]-report["scores"][a+"_overlap"]) < 1e-5
                entries.append({k:sep[k] for k in ("pairwise_error_rate","pairwise_auc","cross_species_confusion_rate")})
            record = dict(top1=acc["accuracy"], folds=entries)
            if name in ("dg","dense") and seed in DEVELOP:
                if head == "original" and baseline:
                    source = baseline/f"seed-{seed}"/f"replay-{name}"
                    old = read(source/"run.json")
                    for k in ("split_sha256","class_order","encoder_cache","torch_version"):
                        assert old[k] == run[k]
                    ck = source/"model.pt"
                elif head == "fresh" and refit:
                    ck = refit/f"seed-{seed}"/f"{name}-base"/"fresh.pt"
                else:
                    ck = None
                if ck:
                    prev = torch.load(ck,weights_only=True)["model_state_dict"]
                    record["identical_to"] = str(ck)
                    assert all(torch.equal(prev[k],v) for k,v in state.items()), ck
            checks[key] = record
        print("Verified both heads",seed,name,flush=True)
    write(folder/"crosscheck.json",checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seed",type=int,choices=DEVELOP+CONFIRM,required=True)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--refit",type=Path)
    opts = parser.parse_args()
    verify(FeatureCache(opts.cache),opts.folder,opts.seed,opts.baseline,opts.refit)
