"""Recreate the first 100-class checkpoint and count training errors eligible for grouping."""

import argparse
from pathlib import Path

import numpy as np
import torch

from refit_heads import (BirdClassifier, FeatureCache, make_protocol, means, read, schedule,
                         verify_source, write)
from run_error_groups import ARMS, CPU, descriptors, encode, geometry, train_arms
from scn_cp.metrics import _hard_pairs
from scn_cp.pairwise import current_groups
from scn_cp.train import _fit_stage
from summarize_correction import on_pairs


def refine_base(dest, run, cache, p, model, rows, x, y, near, random, cutoff, reference):
    """Evaluate the same interventions immediately after stage one, before any replay."""
    args = run["arguments"]
    seen = len(p.stages[0])
    seed = args["seed"]
    # The unseen columns have never been used. Remove them also from readout training.
    model.class_weights = torch.nn.Parameter(model.class_weights[:seen].detach().clone())
    ck = dict(model_args=dict(run["model_args"], num_classes=seen), class_order=p.class_order[:seen].tolist(),
              encoder_cache=cache.metadata, class_names=run["class_names"][:seen],
              model_state_dict={k: v.clone() for k, v in model.state_dict().items()})
    dest.mkdir(exist_ok=False)
    torch.save(ck, dest/"source.pt")
    orders = schedule(seed, len(y), 20 if args["evaluate_on"] == "test" else 2)
    training = train_arms(dest, ck, model, x, y, near, random, orders, seed)
    groups = [dict(anchor=int(cache.image_ids[rows[i]]), a=int(p.class_order[y[i]]), b=int(p.class_order[b]),
                   neighbors=cache.image_ids[rows[nb]].tolist(), cosine=sim.tolist(),
                   random=cache.image_ids[rows[control[2]]].tolist())
              for (i, b, nb, _, sim), control in zip(near, random, strict=True)]
    targets = sorted({tuple(sorted((g["a"], g["b"]))) for g in groups})
    valid = p.validation_indices[np.isin(cache.labels[p.validation_indices], p.stages[0])]
    left, right, _ = _hard_pairs(cache, valid, 32, args["pair_count"], "patch-mean")
    pairs = [(int(a), int(b)) for a, b in zip(left, right)]
    test = p.test_indices[np.isin(cache.labels[p.test_indices], p.stages[0])]
    idx = test if args["evaluate_on"] == "test" else valid
    labels = cache.labels[idx]
    columns = p.class_to_column[labels]
    results = {}
    for arm in ("source", "full-direct", *ARMS):
        state = torch.load(dest/f"{arm}.pt", map_location=CPU, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        if arm == "source":
            held = descriptors(model, len(idx), lambda batch: cache.read(idx[batch]))
        z = encode(model, held)
        logits = model.classify(z).detach().numpy()
        correct = logits.argmax(1) == columns
        hits = np.bincount(columns[correct], minlength=seen)
        stats = means(list(on_pairs(logits, p.class_to_column, labels, pairs).values()))
        result = dict(top1=float(correct.mean()), **stats, **geometry(z, labels, pairs))
        if targets:
            targeted = means(list(on_pairs(logits, p.class_to_column, labels, targets).values()))
            result.update({"target_"+k: v for k, v in targeted.items()})
        results[arm] = dict(scores=result, hits=hits.tolist())
    assert results["source"]["scores"]["top1"] == reference["accuracy"]
    effects = {}
    for arm, row in results.items():
        base = "source" if arm.endswith("-direct") or arm == "unchanged" else "unchanged"
        if arm != "source":
            effects[arm] = dict(reference=base, delta={k: v-results[base]["scores"][k]
                                                       for k, v in row["scores"].items()})
    write(dest/"metrics.json", dict(seed=seed, evaluation_split=args["evaluate_on"], count=len(idx),
                                   class_order=ck["class_order"], counts=np.bincount(columns).tolist(),
                                   cutoff_exclusive=cutoff, groups=groups, training=training,
                                   fixed_pairs=pairs, target_pairs=targets, results=results, effects=effects))


def audit(src, cache, cutoff, dest=None):
    run = read(src/"run.json")
    args = argparse.Namespace(**run["arguments"])
    p = make_protocol(cache.labels, cache.is_train, args.base_classes, args.classes_per_stage,
                      args.validation_fraction, args.seed)
    verify_source(run, run, cache, p, args.seed)
    rows = p.train_indices[np.isin(cache.labels[p.train_indices], p.stages[0])]
    y = p.class_to_column[cache.labels[rows]]
    torch.manual_seed(args.seed)
    model = BirdClassifier(**run["model_args"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=run["optimizer"]["weight_decay"])
    train, _ = _fit_stage(model, opt, cache, p, rows, torch.from_numpy(p.class_to_column),
                          0, args.base_classes, None, None, np.random.default_rng([args.seed, 1]), CPU, args)
    reference = read(src/"metrics.json")["stages"][0]
    assert train["epoch_train_losses"] == reference["epoch_train_losses"], src
    model.eval()
    x = descriptors(model, len(rows), lambda idx: cache.read(rows[idx]))
    z = encode(model, x)
    scores = model.classify(z).detach().numpy()[:, :args.base_classes]
    events, random = current_groups(z.numpy(), y, scores, cutoff, 3, np.random.default_rng([args.seed, 917]))
    if dest is not None:
        refine_base(dest, run, cache, p, model, rows, x, y, events, random, cutoff, reference)
    return dict(source=str(src), seed=args.seed, matched_losses=train["epoch_train_losses"],
                steps=train["optimizer_steps"], training_count=len(rows), seen=args.base_classes,
                errors=int((scores.argmax(1) != y).sum()), cutoff_exclusive=cutoff, groups=len(events),
                error_image_ids=cache.image_ids[rows[scores.argmax(1) != y]].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output of run_error_groups.py")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed is None:
        smoke = args.folder/"smoke"
        cache = FeatureCache(smoke/"cache")
        for name in ("dg-replay", "dg-no-replay", "dense-replay", "dense-no-replay"):
            info = read(smoke/name/"run.json")
            audit(smoke/"sources"/name, cache, info["cutoff_exclusive"], smoke/("base-"+name))
        raise SystemExit
    cache = FeatureCache(args.cache)
    dest = args.folder/f"seed-{args.seed}"
    report = {}
    for name in ("rare14", "ce14", "ce10"):
        info = read(dest/name/"run.json")
        report[name] = audit(Path(info["source"]), cache, info["cutoff_exclusive"],
                             dest/"base-rare14" if name == "rare14" else None)
        print(name, report[name], flush=True)
    write(dest/"base-errors.json", report)
