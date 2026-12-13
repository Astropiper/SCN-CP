"""Verify test predictions, training-only pair membership and matched differences."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_correction import FeatureCache, make_protocol, read
from scn_cp.pairwise import VARIANTS, settings
from summarize_baselines import extract, means
from summarize_correction import on_pairs, predict, transitions
from compare_baseline import compare, draw

ARCHES = ("dg", "dense")
CONTRASTS = {"unfreeze": ("B", "A"), "nearest_vs_random": ("D", "B"),
             "k3_vs_k1": ("D", "C"), "add_ce": ("E", "D"), "add_projection": ("E", "F"),
             "add_binary": ("E", "G"), "binary_vs_ce": ("D", "G")}
METRICS = ("top1", "binary", "confusion", "auc", "hard_top1", "other", "old", "new",
           "forgetting", "stage_top1", "gap")


def validate_events(cache, protocol, run, metrics):
    """Validate positive cache indices and decode negative replay offsets from class quotas."""
    cfg = run["pair_refinement"]
    assert cfg == dict(variant=cfg["variant"], **settings(cfg["variant"]))
    counts = np.bincount(cache.labels[protocol.train_indices])
    capacity = run["replay_budget_bytes"] // (2*(1+cache.num_patches)*cache.feature_dim+8)
    phases, events = [], []
    for classes, stage in zip(protocol.stages, metrics["stages"], strict=True):
        info = stage["pair_refinement"]
        current = protocol.train_indices[np.isin(cache.labels[protocol.train_indices], classes)]
        old = np.sort(protocol.class_order[:stage["first_new_column"]])
        per_class, remainder = divmod(capacity, max(1, len(old)))
        memory = np.repeat(old, np.minimum(counts[old], per_class+(np.arange(len(old)) < remainder)))
        assert len(memory) == stage["replay_samples_before_stage"]
        assert stage["replay_bytes_after_stage"] <= run["replay_budget_bytes"]
        assert info["pool_size"] == len(current)+len(memory)
        assert info["steps"] == cfg["rounds"]*cfg["anchors"]//cfg["batch_events"]
        assert sum(e["exposures"] for e in info["events"]) == cfg["rounds"]*cfg["anchors"]
        assert len(set(e["rows"][0] for e in info["events"])) == len(info["events"]) <= cfg["anchors"]
        allowed = set(current.tolist())
        draws, replay = 0, 0
        for event in info["events"]:
            rows = event["rows"]
            assert all(r < 0 or r in allowed for r in rows)
            actual = [cache.labels[r] if r >= 0 else memory[-r-1] for r in rows]
            assert event["a"] != event["b"] and len(set(rows)) == len(rows)
            assert actual == [event["a"]] + [event["b"]]*cfg["k"]
            assert len(event["similarity"]) == cfg["k"]
            if cfg["sampling"] == "nearest":
                assert event["similarity"] == sorted(event["similarity"], reverse=True)
            draws += event["exposures"]*len(rows)
            replay += event["exposures"]*sum(r < 0 for r in rows)
        assert (draws, replay) == (info["draws"], info["replay_draws"])
        phases.append(info)
        events.extend(info["events"])
    return dict(extra_steps=sum(p["steps"] for p in phases),
                extra_draws=sum(p["draws"] for p in phases),
                extra_replay_draws=sum(p["replay_draws"] for p in phases),
                phase_parameters=phases[0]["parameters"], events=len(events),
                mean_similarity=float(np.mean([e["similarity"] for e in events])),
                still_wrong=sum(e["wrong_before"] for e in events),
                fixed=sum(e["wrong_before"] and not e["wrong_after"] for e in events),
                regressed=sum(not e["wrong_before"] and e["wrong_after"] for e in events),
                unique_pairs=len({tuple(sorted((e["a"], e["b"]))) for e in events}))


def delta(trial, reference):
    return {k: trial[k]-reference[k] for k in METRICS}


def split_pairs(logits, y, pairs, columns, boundary, pair_rows):
    """Keep each pair's weight at 1/25 when attributing the overall change."""
    subsets = {}
    image_columns = columns[y]
    for (a,b), row in zip(pairs, pair_rows, strict=True):
        i, j = sorted((int(columns[a]), int(columns[b])))
        kind = "new_new" if i >= boundary else "old_old" if j < boundary else "old_new"
        row["kind"] = kind
        if kind == "old_new":
            # Lower column wins a tie, consistent with the shared classifier.
            old, new = image_columns == i, image_columns == j
            row["old_to_new"] = float(np.mean(logits[old, i] < logits[old, j]))
            row["new_to_old"] = float(np.mean(logits[new, j] <= logits[new, i]))
        subsets.setdefault(kind, []).append({k:v for k,v in row.items() if k != "kind"})
    return {k:dict(count=len(rows), contribution=sum(r["binary_error"] for r in rows)/len(pairs),
                   **means(rows)) for k,rows in subsets.items()}


def audit_seed(folder, baseline, cache, seed, variants):
    ref = read(baseline/f"seed-{seed}/replay-dg/run.json")
    args = ref["arguments"]
    p = make_protocol(cache.labels, cache.is_train, args["base_classes"], args["classes_per_stage"],
                      args["validation_fraction"], seed)
    assert ref["encoder_cache"] == cache.metadata and p.class_order.tolist() == ref["class_order"]
    y = cache.labels[p.test_indices]
    assert len(y) == 5794
    records, effects, checks, curves, changes, per_pair = {}, {}, {}, {}, {}, {}
    pairs, strata = None, {}
    for arch in ARCHES:
        initial_losses = None
        for group in ["base", *variants]:
            name = f"{arch}-{group}"
            dest = (baseline/f"seed-{seed}"/f"replay-{arch}" if group == "base"
                    else folder/f"seed-{seed}"/name)
            run, m = read(dest/"run.json"), read(dest/"metrics.json")
            for k in ("encoder_cache", "class_order", "split_sha256", "split_sizes", "stages",
                      "trainable_parameters", "optimizer", "device", "torch_version", "replay_budget_bytes"):
                assert run[k] == ref[k], (dest, k)
            ignore = {"command", "output", "cache", "dg", "pair_refinement"}
            assert {k:v for k,v in run["arguments"].items() if k not in ignore} == {
                k:v for k,v in args.items() if k not in ignore}
            assert run["arguments"]["dg"] == (arch == "dg")
            assert run["active_units"] == (205 if arch == "dg" else 2048)
            assert run["arguments"].get("pair_refinement", "base") == group
            assert all(s["epochs_trained"] == 10 and s["stop_reason"] == "fixed_epochs" for s in m["stages"])
            if group == "base":
                initial_losses = m["stages"][0]["epoch_train_losses"]
            elif args.get("descriptor_source") == "patch-only":
                assert m["stages"][0]["epoch_train_losses"] == initial_losses, (dest, "unmatched base training")
            assert m["evaluation_split"] == "test"
            local = [tuple(v["class_ids"]) for v in m["separation"]["pairs"]]
            if pairs is None:
                pairs = local
            assert local == pairs and len(local) == 25
            row = extract(run, m)
            assert row["steps"] == 1550 and row["parameters"] == 1822592
            if group != "base":
                row.update(validate_events(cache, p, run, m))
            # Independent full-set re-evaluation of the saved checkpoint, with class ID remapping.
            logits = predict(dest, cache, p.test_indices, run)
            pred = p.class_order[logits.argmax(1)]
            pair_rows = list(on_pairs(logits, p.class_to_column, y, pairs).values())
            per_pair[name] = pair_rows
            measured = means(pair_rows)
            strata[name] = split_pairs(logits, y, pairs, p.class_to_column,
                                       m["stages"][-1]["first_new_column"], pair_rows)
            assert abs(sum(v["contribution"] for v in strata[name].values())-row["binary"]) < 1e-10
            old = p.class_to_column[y] < m["stages"][-1]["first_new_column"]
            check = dict(top1=float(np.mean(pred == y)), old=float(np.mean(pred[old] == y[old])),
                         new=float(np.mean(pred[~old] == y[~old])), binary=measured["binary_error"],
                         confusion=measured["confusion"], auc=measured["auc"])
            for k, v in check.items():
                assert abs(v-row[k]) < 1e-10, (dest, k, v, row[k])
            checks[name] = check
            if group == "base":
                original = pred
                base_errors = np.array([r["binary_error"] for r in pair_rows])
            err = np.array([r["binary_error"] for r in pair_rows])
            row.update(pairs_better=int((err < base_errors).sum()), pairs_worse=int((err > base_errors).sum()))
            # On the full test set, each image is counted once, even for a species in multiple pairs.
            in_pairs = np.isin(y, np.unique(pairs))
            row.update(selected_micro=float(np.mean(pred[in_pairs] == y[in_pairs])),
                       remaining_micro=float(np.mean(pred[~in_pairs] == y[~in_pairs])))
            transition = transitions(original, pred, y, pairs)
            row.update(hard_top1=measured["hard_top1"], other=float(transition["other_after"]))
            assert abs(row["hard_top1"] + row["other"] + row["confusion"] - 1.) < 1e-10
            changes[name] = {**transition, "fixed_images": int(np.sum((original != y) & (pred == y))),
                             "lost_images": int(np.sum((original == y) & (pred != y))),
                             "old_net_correct": int(np.sum(pred[old] == y[old]) - np.sum(original[old] == y[old])),
                             "new_net_correct": int(np.sum(pred[~old] == y[~old]) - np.sum(original[~old] == y[~old]))}
            records[name] = row
            curves[name] = [dict(seen=s["seen_classes"], top1=s["accuracy"], old=s["old_accuracy"],
                                 new=s["new_accuracy"]) for s in m["stages"]]
            if group != "base":
                effects[name+"_vs_base"] = delta(row, records[arch+"-base"])
            print(f"Verified {seed} {name}   Top-1 {row['top1']:.2%}   pair error {row['binary']:.2%}", flush=True)
        for label, (a, b) in CONTRASTS.items():
            if a in variants and b in variants:
                effects[arch+"-"+label] = delta(records[arch+"-"+a], records[arch+"-"+b])
    for group in ["base", *variants]:
        effects["dg_vs_dense-"+group] = delta(records["dg-"+group], records["dense-"+group])
    return dict(runs=records, effects=effects, transitions=changes, crosscheck=checks, stages=curves,
                pairs=pairs, per_pair=per_pair, strata=strata)


def summarize(folder, baseline, cache, seeds, variants):
    by_seed = {s:audit_seed(folder, baseline, cache, s, variants) for s in seeds}
    def avg(field):
        return {name: means([v[field][name] for v in by_seed.values()]) for name in by_seed[seeds[0]][field]}
    settings = read(baseline/"summary.json")["settings"]["arguments"]
    return dict(seeds=seeds, variants=variants, baseline=str(baseline), split="test",
                descriptor_source=settings.get("descriptor_source", "full"),
                aggregation="Equal seed weight. Hard metrics use equal weight for each of 25 pairs. "
                            "Changes are candidate minus reference, in fractions. Other = third-species predictions.",
                means=avg("runs"), mean_effects=avg("effects"), mean_transitions=avg("transitions"), by_seed=by_seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    args = p.parse_args()
    seeds = read(args.baseline/"summary.json")["seeds"]
    data = summarize(args.folder, args.baseline, FeatureCache(args.cache), seeds, list(VARIANTS))
    (args.folder/"summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    for arch in ARCHES:
        for key in ("D", "E"):
            target = args.folder/f"{arch}-{key}-vs-base"
            target.mkdir(exist_ok=True)
            result = compare(args.baseline, "replay-"+arch, str(args.folder/"seed-{seed}"/f"{arch}-{key}"))
            (target/"comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            draw(result, target)
    from plot_pairs import plot
    plot(args.folder, data)


if __name__ == "__main__":
    main()
