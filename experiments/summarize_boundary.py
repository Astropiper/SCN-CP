"""Pre-specified paired contrasts and validation gate for the DG gradient study."""
import argparse
from pathlib import Path

import numpy as np

from evaluate_boundary import CONFIRM, DEVELOP, MAIN, PROBES, average, read, write

COMPARISONS = [("near", "dg"), ("random", "dg"), ("near", "random"), ("near", "dense"),
               ("dg", "dense"), ("near-fixed", "dg-fixed"), ("dg-fixed", "dg"),
               ("near-fixed", "near"), ("dg","switch"), ("dg-fixed","switch-fixed"),
               ("switch-fixed", "switch")]


def delta(a, b):
    return {k:a[k]-b[k] for k in a.keys() & b.keys()}


def foldmean(blocks):
    return average([v for v in blocks if v])


def scores(record):
    out = {k:record[k] for k in ("top1", "old", "new", "forgetting", "predicted_new") if record[k] is not None}
    out.update(foldmean([f["scores"] for f in record["folds"]]))
    return out


def diagnostics(record):
    stats = {}
    for key in ("fused", "response", "code"):
        d = foldmean([f["probes"][key] for f in record["folds"]])
        for name in ("binary_error", "auc"):
            if name in d:
                stats[key+"_"+name] = d[name]
    stats.update(foldmean([f["support_diff"] for f in record["folds"]]))
    if "retention" in record:
        stats["retention"] = record["retention"]
    return stats


def strata(report, head):
    out = {}
    for kind in ("old_old", "old_new", "new_new"):
        rows = [[r[head] for r in fold["details"] if r["kind"] == kind] for fold in report["folds"]]
        out[kind] = dict(counts=list(map(len,rows)), **foldmean([average(x) for x in rows]))
    return out


def group(folder):
    data = read(folder/"evaluation.json")
    train = read(folder/"training.json")
    stages = data["stages"]
    final = stages[-1]
    meta = train["stages"]
    inc = meta[1:]
    diag = diagnostics(final)
    diag.update(mean_retention=float(np.mean([s["retention"] for s in stages[1:]])),
                extra_grad=float(np.mean([s["extra_grad"] for s in inc])),
                update=float(np.mean([s["projection_update"] for s in inc])))
    original = scores(final)
    original["stage_top1"] = float(np.mean([s["top1"] for s in stages]))
    original["new_at_arrival"] = float(np.mean([s["new"] for s in stages[1:]]))
    return dict(original=original, fresh=scores(data["fresh"]), diag=diag,
                strata=dict(original=strata(final,"original"),fresh=strata(data["fresh"],"fresh")),
                switch=data["immediate_switch"],
                stages=[dict(**scores(s), **diagnostics(s)) for s in stages],
                steps=sum(s["steps"] for s in meta), head_steps=train["head"]["steps"],
                incremental_seconds=train["incremental_seconds"], head_seconds=train["refit_seconds"],
                peak_bytes=train["peak_rss_bytes"])


def validation_counts(folder):
    """Each fold/pair contributes six decisions and nine score comparisons.

    Counts are descriptive; photos and species can appear in several pairs.
    """
    data = [read(folder/g/"evaluation.json") for g in ("dg", "near")]
    result = {}
    for head in ("original", "fresh"):
        left, right = [d["stages"][-1] if head == "original" else d[head] for d in data]
        by_kind = {}
        for x, y in zip(left["folds"], right["folds"], strict=True):
            for a, b in zip(x["details"], y["details"], strict=True):
                assert a["pair"] == b["pair"] and a["kind"] == b["kind"]
                stats = by_kind.setdefault(a["kind"], dict(pairs=0, error_delta=0, better=0,
                                                           worse=0, unchanged=0, auc_wins_delta=0.))
                diff = delta(b[head], a[head])
                errors = round(6*diff["binary_error"])
                stats["pairs"] += 1
                stats["error_delta"] += errors
                stats["better" if errors < 0 else "worse" if errors > 0 else "unchanged"] += 1
                stats["auc_wins_delta"] += round(18*diff["auc"])/2
        result[head] = by_kind
    return result


def check_gate(contrast):
    h, f = contrast["original"], contrast["fresh"]
    # Compare unrounded proportions, allowing only floating-point roundoff at equality.
    eps = 1e-12
    return dict(error=f["binary_error"] <= -.01+eps, auc=f["auc"] >= .005-eps,
                original_error=h["binary_error"] <= eps, top1=h["top1"] >= -.003-eps,
                old=h["old"] >= -.005-eps, new=h["new"] >= -.01-eps,
                forgetting=h["forgetting"] <= .005+eps)


def summarize(root, confirm=False):
    seeds = CONFIRM if confirm else DEVELOP
    groups = MAIN if confirm else MAIN + PROBES
    fields = ["original","fresh","diag"]
    by_seed, differences = {}, {}
    protocol = None
    for seed in seeds:
        folder = root/f"seed-{seed}"
        run = read(folder/"run.json")
        this_protocol = (run["model"]["descriptor_source"], run.get("pair_feature", "cls"))
        if protocol is not None and protocol != this_protocol:
            raise ValueError("Incompatible input or pair feature across seeds")
        protocol = this_protocol
        results = {k:group(folder/k) for k in groups}
        by_seed[seed] = results
        paired = {a+"__"+b:{h:delta(results[a][h],results[b][h]) for h in fields}
                  for a,b in COMPARISONS if a in results and b in results}
        if not confirm:
            for label, fixed, trainable in (("near_interaction","near-fixed__dg-fixed","near__dg"),
                                            ("switch_interaction","dg-fixed__switch-fixed","dg__switch")):
                paired[label] = {h:delta(paired[fixed][h],paired[trainable][h]) for h in fields}
        differences[seed] = paired
    means = {name:{key:average([v[name][key] for v in by_seed.values()]) for key in fields}
             for name in groups}
    effects = {key:{h:average([d[key][h] for d in differences.values()]) for h in fields}
               for key in differences[seeds[0]]}
    gate = check_gate(effects["near__dg"])
    summary = dict(split="test" if confirm else "validation", seeds=seeds, means=means,
                   descriptor_source=protocol[0], pair_feature=protocol[1],
                   paired_means=effects, paired=differences, by_seed=by_seed,
                   thresholds=gate, pass_gate=all(gate.values()))
    if confirm:
        for c in ("near__dg", "near__random"):
            summary[c+"_consistent"] = sum(d[c]["fresh"]["binary_error"]<0 and d[c]["fresh"]["auc"]>0
                                           for d in differences.values())
    else:
        summary["near_minus_dg_counts"] = {s:validation_counts(root/f"seed-{s}") for s in seeds}
    dest = root/("confirmation.json" if confirm else "summary.json")
    write(dest,summary)
    print("Group                Top1   Old   New   Forget Error  AUC   Fresh error/AUC")
    for name,m in means.items():
        nums = [m["original"][k] for k in ("top1","old","new","forgetting","binary_error","auc")]
        nums += [m["fresh"][k] for k in ("binary_error","auc")]
        print(f"{name:18s}", *(f"{n*100:6.2f}" for n in nums))
    print("Thresholds",gate)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--confirm",action="store_true")
    args = parser.parse_args()
    summarize(args.folder,args.confirm)
