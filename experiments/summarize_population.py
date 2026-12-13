"""Evaluate held-out support frequencies, independent of the training-time counters."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from run_correction import read, BirdClassifier, FeatureCache
from scn_cp.discrimination import support


@torch.inference_mode()
def held_out(path, cache, pairs):
    state = torch.load(path/"model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**state["model_args"])
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    selected = np.unique(pairs)
    rows = np.flatnonzero(~cache.is_train & np.isin(cache.labels,selected))
    y = cache.labels[rows]
    k = round(model.dg_projection.out_features * state["model_args"]["active_fraction"])
    codes = torch.cat([model.encode(cache.read(rows[i:i+32])) for i in range(0,len(rows),32)])
    if model.active_units == k:
        assert torch.all((codes>0).sum(1)==k)
    masks = support(codes, k).numpy()
    class_masks = {c:masks[y==c] for c in selected}
    rare, selective, within, between, individual = [],[],[],[],[]
    for a,b in pairs:
        for c,rival in ((a,b),(b,a)):
            z = class_masks[c]
            own = (z.sum(0) - z) / (len(z)-1)
            other = class_masks[rival].mean(0)
            rare.append(float((z * (own<.20)).mean(0).sum()/k))
            individual.append(float((z * (own==0)).mean(0).sum()/k))
            selective.append(float((z * (own>=.30) * (own-other>.15)).mean(0).sum()/k))
            within.append(float((z * own).mean(0).sum()/k))
            between.append(float((z * other).mean(0).sum()/k))
    return dict(rare=float(np.mean(rare)), unique=float(np.mean(individual)),
                selective=float(np.mean(selective)), within=float(np.mean(within)),
                between=float(np.mean(between)), support_gap=float(np.mean(within)-np.mean(between)))


def summarize(path, cache, ref, reference_metrics):
    config, metrics = read(path/"run.json"),read(path/"metrics.json")
    args = config["arguments"]
    assert config["device"] == ref["device"] and config["encoder_cache"] == ref["encoder_cache"] == cache.metadata
    for key in ("class_order", "stages", "split_sha256", "trainable_parameters", "torch_version"):
        assert config[key] == ref[key]
    for key in ("epochs","batch_size","lr","replay_mib","adaptive_sampling","adaptive_stopping",
                "validation_fraction","seed","descriptor_source","pair_feature"):
        assert args.get(key) == ref["arguments"].get(key)
    assert metrics["evaluation_split"] == "test"
    check = read(path/"crosscheck.json")
    assert check["count"] == 5794 and abs(check["cpu_top1"]-metrics["final_accuracy"]) < .002
    sep = metrics["separation"]
    pairs = [v["class_ids"] for v in sep["pairs"]]
    stages = metrics["stages"]
    if args.get("descriptor_source") == "patch-only":
        assert stages[0]["epoch_train_losses"] == reference_metrics["stages"][0]["epoch_train_losses"], (
            "Unmatched base training trajectory. Check the baseline's CPU thread count.", path)
    result = dict(top1=metrics["final_accuracy"], old=stages[-1]["old_accuracy"], new=stages[-1]["new_accuracy"],
                  forgetting=metrics["old_class_forgetting"], stage_top1=metrics["average_stage_accuracy"],
                  confusion=sep["cross_species_confusion_rate"], binary=sep["pairwise_error_rate"],
                  auc=sep["pairwise_auc"], cosine_gap=sep["cosine_gap"], seconds=metrics["elapsed_seconds"],
                  cpu_delta=check["cpu_top1"]-metrics["final_accuracy"])
    result.update(held_out(path,cache,pairs))
    if args["dg"]:
        assert abs(result["between"] - sep["between_support_overlap"]) < .0001
    if "discrimination" in stages[-1]:
        phases = [s["discrimination"] for s in stages]
        rounds = [r for ph in phases for r in ph["rounds"]]
        reasons = Counter(ph["stop_reason"] for ph in phases)
        for ph, stage in zip(phases, stages):
            n = ph["selected_round"]
            assert sum(ph["available_samples"][:stage["first_new_column"]]) == stage["replay_samples_before_stage"]
            if n:
                assert ph["rounds"][n-1]["accepted_by_guard"]
                assert ph["selected"] == ph["rounds"][n-1]["validation"]
        result.update(rounds=len(rounds), selected_rounds=sum(ph["selected_round"] for ph in phases),
                      reverted=sum(bool(ph["rounds"]) and not ph["selected_round"] for ph in phases),
                      extra_steps=sum(r["steps"] for r in rounds), extra_samples=sum(r["samples"] for r in rounds),
                      entered=float(np.mean([r["units_entered"] for r in rounds])),
                      supported_entries=float(np.mean([r["supported_entries"] for r in rounds])))
        for k in ("already_accurate","gap_target","error_target","round_limit"):
            result[k] = reasons[k]
    return result, pairs


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--baseline",type=Path,default=Path("runs/dg-correction-20261211"))
    p.add_argument("--patch-only", action="store_true", help="Compare with the patch-only four-group baseline.")
    p.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--seeds",type=int,nargs="+",default=[42,73])
    args=p.parse_args()
    cache = FeatureCache(args.cache)
    records = {}
    for seed in args.seeds:
        row = {}
        reference_pairs = None
        for arch in ("dg","dense"):
            baseline_name = f"replay-{arch}" if args.patch_only else f"{arch}-ce"
            baseline = args.baseline / f"seed-{seed}" / baseline_name
            ref = read(baseline / "run.json")
            reference_metrics = read(baseline / "metrics.json")
            for mode in ("baseline","ce","rare","group"):
                name = f"{arch}-{mode}"
                path = baseline if mode == "baseline" else args.directory / f"seed-{seed}" / name
                if mode == "baseline" and not (path / "crosscheck.json").exists():
                    from run_correction import crosscheck
                    crosscheck(args.cache, path, ref, reference_metrics)
                row[name], pairs = summarize(path,cache,ref,reference_metrics)
                if reference_pairs is None:
                    reference_pairs = pairs
                assert reference_pairs == pairs and len(pairs)==25
        records[seed] = row
        print("Verified",seed,flush=True)
    means = {name:{k:float(np.mean([v[name][k] for v in records.values()])) for k in stats}
             for name,stats in next(iter(records.values())).items()}
    for name, v in means.items():
        print(name, *(f"{v[k]:.2%}" for k in ("top1","confusion","binary","auc","forgetting","rare","selective","within","between")))
    effects = {}
    for seed, row in records.items():
        effects[seed] = {}
        for arch in ("dg", "dense"):
            base = row[f"{arch}-baseline"]
            for mode in ("ce", "rare", "group"):
                name = f"{arch}-{mode}"
                effects[seed][name] = {key: row[name][key] - base[key] for key in
                                       ("top1", "old", "new", "forgetting", "binary", "confusion", "auc")}
    info = dict(baseline=str(args.baseline), split="test", seeds=args.seeds, paired_effects=effects,
                mean_effects={name: {key: float(np.mean([row[name][key] for row in effects.values()]))
                                     for key in stats} for name, stats in next(iter(effects.values())).items()},
                descriptor_source="patch-only" if args.patch_only else "full",
                aggregation="Macro mean by seed. Support rates are averaged equally over both directions of 25 pairs. Dense ranks are diagnostics only.",
                means=means, by_seed=records)
    (args.directory/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
