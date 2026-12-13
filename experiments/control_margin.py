"""Swap only correct low-margin anchors for random correct images of the same species."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from run_constrained import (ARMS, CPU, BirdClassifier, FeatureCache, descriptors, encode, mine,
                             protocol_for, read, refine, score, training_pool, write)


def swap(groups, y, correct, seed, repetition):
    """Preserve distinct anchors, including when every available A is already used."""
    other = list(groups)
    for a in sorted({g.a for g in groups if not g.error}):
        pool = np.flatnonzero((y == a) & correct)
        idx = [i for i,g in enumerate(groups) if g.a == a and not g.error]
        rng = np.random.default_rng([seed, 919, a, repetition])
        for i, anchor in zip(idx, rng.choice(pool, len(idx), replace=False), strict=True):
            # This control uses the margin arm only. Its A references are always disabled.
            other[i] = replace(groups[i], anchor=int(anchor), reference=None)
    return other


def check(cache, path, smoke):
    run = read(path/"run.json")
    report = read(path/"metrics.json")
    seed, base = run["seed"], run["base"]
    src = read(Path(run["source"])/"run.json")
    p = protocol_for(cache, src, seed)
    ck = torch.load(run["checkpoint"], map_location=CPU, weights_only=True)
    model = BirdClassifier(**ck["model_args"]).eval()
    model.load_state_dict(ck["model_state_dict"])
    # Build the fixed pool with the original descriptor parameters.
    x, labels, _ = training_pool(cache, p, model, src, base, smoke)
    y = p.class_to_column[labels]
    z = encode(model, x)
    logits = model.classify(z).detach().numpy()
    groups = mine(z.numpy(), y, logits, seed)
    assert [g.anchor for g in groups] == [g["anchor"] for g in run["groups"]]
    draws = run["training"]["margin"]["draws"]
    correct = logits.argmax(1) == y
    trials = []
    states = []
    for r in range(5):
        control = swap(groups, y, correct, seed, r)
        model.load_state_dict(ck["model_state_dict"])
        stats = refine(model, x, y, control, ARMS["margin"], seed)
        assert stats["draws"] == draws and stats["steps"] == run["training"]["margin"]["steps"]
        assert len(set(g.anchor for g in control)) == len(groups)
        states.append({k: v.clone() for k,v in model.state_dict().items()})
        trials.append(dict(anchors=[g.anchor for g in control], draws=draws, forwards=stats["forwards"],
                           steps=stats["steps"], retained=sum(g.anchor == h.anchor for g,h in
                                                              zip(groups, control) if not g.error)))
    seen = len(ck["class_order"])
    split = "validation" if smoke else "test"
    rows = p.validation_indices if smoke else p.test_indices
    rows = rows[p.class_to_column[cache.labels[rows]] < seen]
    held = descriptors(model, len(rows), lambda idx: cache.read(rows[idx]))
    stages = None if base else read(Path(run["source"])/"metrics.json")["stages"]
    for trial, state in zip(trials, states, strict=True):
        model.load_state_dict(state)
        with torch.no_grad():
            scores = torch.cat([model.classify(v) for v in encode(model, held).split(32)]).numpy()
        trial["scores"], _ = score(scores, cache.labels[rows], p, report["fixed_pairs"],
                                   report["directions"], seen, stages)
    reference = report[split]["scores"]["margin"]
    avg = {k: float(np.mean([t["scores"][k] for t in trials])) for k in trials[0]["scores"]}
    write(path/"margin-control.json", dict(split=split, trials=trials, mean=avg,
                                           margin_minus_random={k: reference[k]-v for k,v in avg.items()}))
    print(path, f'margin {reference["top1"]:.3%} random A {avg["top1"]:.3%}', flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    args = p.parse_args()
    small = FeatureCache(args.folder/"smoke"/"cache")
    for name in ("dg-replay", "dg-no-replay", "dense-replay", "dense-no-replay"):
        check(small, args.folder/"smoke"/"branches"/name, True)
    cache = FeatureCache(args.cache)
    for f in sorted(args.folder.glob("seed-*/*rare14/metrics.json")):
        check(cache, f.parent, False)
