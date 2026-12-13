"""Within-stage validation controls. Discard each branch before the next stage."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from run_correction import BirdClassifier, FeatureCache, make_protocol, read
from scn_cp.discrimination import _inputs, _score
from scn_cp.metrics import _hard_pairs
from scn_cp.pairwise import ErrorHistory, VARIANTS, candidates, match, optimize, settings
from scn_cp.replay import ReplayBuffer
from scn_cp.train import _fit_stage
from summarize_baselines import means
from summarize_correction import on_pairs

BRANCHES = {**VARIANTS,
            "E_random": replace(VARIANTS["E"], sampling="random"),
            "E_frozen": replace(VARIANTS["E"], scope="projection")}
EFFECTS = {"unfreeze_mixed": ("E", "E_frozen"), "nearest_mixed": ("E", "E_random"),
           "unfreeze_binary": ("B", "A"), "nearest_binary": ("D", "B"),
           "add_projection": ("E", "F"), "add_binary": ("E", "G"), "add_ce": ("E", "D"),
           "k3_vs_k1": ("D", "C"), "mixed_vs_none": ("E", "base")}


def audit_stage(model, cache, p, rows, memory, history, seen, seed, stage):
    # Hold descriptors, available rows, errors, and batch orders fixed across arms.
    device = torch.device("cpu")
    x = _inputs(model, cache, rows, device)
    ids = rows.copy()
    labels = cache.labels[rows]
    if len(memory):
        offsets = np.arange(len(memory))
        x = torch.cat((x, _inputs(model, cache, offsets, device, memory)))
        labels = np.r_[labels, memory.labels]
        ids = np.r_[ids, -1-offsets]
    y = p.class_to_column[labels]
    code, train_scores = _score(model, x, seen)
    chosen = candidates(history, ids, y, train_scores, settings("E")["anchors"])
    assert len(chosen) == 64
    val = p.validation_indices[p.class_to_column[cache.labels[p.validation_indices]] < seen]
    vx = _inputs(model, cache, val, device)
    left, right, _ = _hard_pairs(cache, val, 32, 25)
    pairs = list(zip(left, right))
    assert len(pairs) == 25

    def evaluate(branch):
        _, logits = _score(branch, vx, seen)
        pair_stats = means(list(on_pairs(logits, p.class_to_column, cache.labels[val], pairs).values()))
        return dict(top1=float(np.mean(logits.argmax(1) == p.class_to_column[cache.labels[val]])),
                    binary=pair_stats["binary_error"], confusion=pair_stats["confusion"],
                    auc=pair_stats["auc"], hard_top1=pair_stats["hard_top1"])

    results = {"base": evaluate(model)}
    selections = {}
    for name, variant in BRANCHES.items():
        cfg = settings("E")
        cfg.update(vars(variant))
        rng, shuffle = [np.random.default_rng([seed, stage, 173, n]) for n in (0, 1)]
        key = (variant.sampling, variant.k)
        if key not in selections:
            selections[key] = match(code.numpy(), y, chosen, variant, rng)
        branch = deepcopy(model)
        info = optimize(branch, x, y, seen, selections[key], cfg, shuffle)
        assert info["steps"] == 40 and set(info["exposures"]) == {5}
        results[name] = evaluate(branch)
    effects = {k:{metric:results[a][metric]-results[b][metric] for metric in results[a]}
               for k,(a,b) in EFFECTS.items()}
    return dict(stage=stage, seen=seen, validation=len(val), results=results, effects=effects,
                pairs=np.column_stack((left, right)).tolist(),
                selection={f"{key[0]}-{key[1]}":[ids[np.r_[i, other]].tolist() for i, _, other, _, _ in ev]
                           for key, ev in selections.items()})


def run(cache, reference):
    run = read(reference/"run.json")
    args = argparse.Namespace(**run["arguments"])
    assert not (args.adaptive_sampling or args.adaptive_stopping or args.separation_weight)
    assert run["encoder_cache"] == cache.metadata and run["device"] == "cpu" and args.replay
    p = make_protocol(cache.labels, cache.is_train, args.base_classes, args.classes_per_stage,
                      args.validation_fraction, args.seed)
    assert p.class_order.tolist() == run["class_order"]
    torch.manual_seed(args.seed)
    model = BirdClassifier(**run["model_args"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=run["optimizer"]["weight_decay"])
    rng = np.random.default_rng([args.seed, 1])
    memory = ReplayBuffer((cache.num_patches+1, cache.feature_dim), run["replay_budget_bytes"], args.seed)
    stages, seen = [], 0
    for step, new_classes in enumerate(p.stages, 1):
        old = seen
        seen += len(new_classes)
        rows = p.train_indices[np.isin(cache.labels[p.train_indices], new_classes)]
        errors = ErrorHistory()
        _fit_stage(model, opt, cache, p, rows, torch.from_numpy(p.class_to_column), old, seen, memory,
                   None, rng, torch.device("cpu"), args, errors=errors)
        stages.append(audit_stage(model, cache, p, rows, memory, errors, seen, args.seed, step))
        memory.update(cache, rows)
        print(reference, step, "of", len(p.stages), flush=True)
    saved = torch.load(reference/"model.pt", weights_only=True, map_location="cpu")["model_state_dict"]
    assert all(torch.equal(v, saved[k]) for k,v in model.state_dict().items()), "Baseline diverged"
    return dict(reference=str(reference), identical_baseline=True, stages=stages,
                mean_effects={k:means([s["effects"][k] for s in stages]) for k in EFFECTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    seeds = read(args.baseline/"summary.json")["seeds"]
    audit = args.folder/"validation-controls"
    audit.mkdir(exist_ok=True)
    collected = {}
    for arch in ("dg", "dense"):
        runs = {}
        for seed in seeds:
            path = audit/f"{arch}-{seed}.json"
            ref = args.baseline/f"seed-{seed}"/f"replay-{arch}"
            trial = run(cache, ref)
            path.write_text(json.dumps(trial, indent=2, allow_nan=False)+"\n")
            runs[seed] = trial["mean_effects"]
        collected[arch] = dict(by_seed=runs, mean={k:means([r[k] for r in runs.values()]) for k in EFFECTS})
    summary = dict(split="validation", seeds=seeds, stages="Equal weight on stages then seeds; repeated images.",
                   contrasts=EFFECTS, branches={k:vars(v) for k,v in BRANCHES.items()}, **collected)
    (audit/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
