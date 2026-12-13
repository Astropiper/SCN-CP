"""Factorial comparison of correct references, pair balancing and low-margin groups."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from refit_heads import (BirdClassifier, FeatureCache, final_replay, make_protocol, means,
                         read, small_cache, verify_source, write)
from run_baselines import configuration, run_training
from run_error_groups import CPU, descriptors, encode, geometry, on_pairs
from scn_cp.constrained import ARMS, mine, refine
from scn_cp.metrics import _hard_pairs
from scn_cp.train import _forgetting


def protocol_for(cache, run, seed):
    a = run["arguments"]
    p = make_protocol(cache.labels, cache.is_train, a["base_classes"], a["classes_per_stage"],
                      a["validation_fraction"], seed)
    verify_source(run, run, cache, p, seed)
    assert a["descriptor_source"] == "patch-only" and a["pair_feature"] == "patch-mean"
    assert not a["adaptive_sampling"] and not a["adaptive_stopping"]
    return p


def training_pool(cache, p, model, run, base, smoke):
    if not base and run["arguments"]["replay"]:
        bank = final_replay(cache, p, run)
        if not smoke:
            assert np.all(np.bincount(bank.labels, minlength=200) == 5) and len(bank) == 1000
        assert bank.used_bytes <= run["replay_budget_bytes"]
        x = descriptors(model, len(bank), lambda idx: bank.read(idx)[0])
        return x, bank.labels, dict(pool="final_replay", replay_bytes=bank.used_bytes)
    assert base or smoke
    rows = p.train_indices[np.isin(cache.labels[p.train_indices], p.stages[0 if base else -1])]
    x = descriptors(model, len(rows), lambda idx: cache.read(rows[idx]))
    return x, cache.labels[rows], dict(pool="current", image_ids=cache.image_ids[rows].tolist(), replay_bytes=0)


def score(logits, labels, p, pairs, directions, seen, stages=None):
    y = p.class_to_column[labels]
    pred = logits.argmax(1)
    hits = np.bincount(y[pred == y], minlength=seen)
    counts = np.bincount(y, minlength=seen)
    accuracy = hits / counts
    result = dict(top1=float(hits.sum()/len(y)), **means(list(on_pairs(logits, p.class_to_column,
                                                                       labels, pairs).values())))
    if directions:
        # Freeze these species and directions at source errors for every intervention.
        targets = sorted({tuple(sorted(pair)) for pair in directions})
        rows = on_pairs(logits, p.class_to_column, labels, targets)
        result.update({"target_"+k:v for k,v in means(list(rows.values())).items()})
        a, b = p.class_to_column[np.array(directions)].T
        result.update(anchor_recall=float(accuracy[a].mean()), rival_recall=float(accuracy[b].mean()),
                      a_to_b=float(np.mean([(pred[y == i] == j).mean() for i,j in zip(a,b)])),
                      b_to_a=float(np.mean([(pred[y == j] == i).mean() for i,j in zip(a,b)])))
    if stages:
        old = stages[-1]["first_new_column"]
        last = dict(stages[-1], class_accuracy=accuracy.tolist())
        result.update(old=float(hits[:old].sum()/counts[:old].sum()),
                      new=float(hits[old:].sum()/counts[old:].sum()),
                      forgetting=_forgetting(stages[:-1]+[last]),
                      stage_top1=float(np.mean([s["accuracy"] for s in stages[:-1]]+[result["top1"]])))
    return result, hits.tolist()


@torch.no_grad()
def evaluate_arms(cache, p, model, state, dest, base, smoke, source, directions, pair_count):
    seen = len(state["class_order"])
    def restrict(idx):
        return idx[p.class_to_column[cache.labels[idx]] < seen]
    val = restrict(p.validation_indices)
    left, right, _ = _hard_pairs(cache, val, 32, pair_count, "patch-mean")
    pairs = [(int(a), int(b)) for a, b in zip(left, right)]
    if not base:
        assert [list(t) for t in pairs] == [r["class_ids"] for r in source["separation"]["pairs"]]
    splits = {"validation": val}
    if not smoke:
        splits["test"] = restrict(p.test_indices)
    reports = {}
    for split, idx in splits.items():
        held = descriptors(model, len(idx), lambda batch: cache.read(idx[batch]))
        labels = cache.labels[idx]
        scores, counts = {}, {}
        for name in ("source", *ARMS):
            ck = state if name == "source" else torch.load(dest/f"{name}.pt", map_location=CPU, weights_only=True)
            model.load_state_dict(ck["model_state_dict"])
            z = encode(model, held)
            logits = torch.cat([model.classify(part) for part in z.split(32)]).numpy()
            stages = source["stages"] if not base and source["evaluation_split"] == split else None
            row, counts[name] = score(logits, labels, p, pairs, directions, seen, stages)
            scores[name] = dict(**row, **geometry(z, labels, pairs))
        if split == source["evaluation_split"]:
            assert scores["source"]["top1"] == source["stages"][0 if base else -1]["accuracy"]
        reports[split] = dict(n=len(idx), counts=np.bincount(p.class_to_column[labels]).tolist(),
                              scores=scores, hits=counts)
    return dict(fixed_pairs=pairs, directions=directions, **reports)


def trial(cache, src, ckpath, dest, seed, base, smoke=False, steps=5):
    run = read(src/"run.json")
    p = protocol_for(cache, run, seed)
    state = torch.load(ckpath, map_location=CPU, weights_only=True)
    seen = len(p.stages[0]) if base else len(p.class_order)
    assert state["class_order"] == run["class_order"][:seen] and state["encoder_cache"] == cache.metadata
    assert state["model_args"] == dict(run["model_args"], num_classes=seen)
    model = BirdClassifier(**state["model_args"]).eval()
    original = state["model_state_dict"]
    model.load_state_dict(original)
    x, labels, pool = training_pool(cache, p, model, run, base, smoke)
    y = p.class_to_column[labels]
    z = encode(model, x)
    logits = model.classify(z).detach().numpy()
    groups = mine(z.numpy(), y, logits, seed)
    directions = sorted({(int(p.class_order[g.a]), int(p.class_order[g.b])) for g in groups if g.error})
    dest.mkdir(exist_ok=False, parents=True)
    info = dict(seed=seed, base=base, source=str(src), checkpoint=str(ckpath),
                checkpoint_sha256=sha256(ckpath.read_bytes()).hexdigest(), split_sha256=run["split_sha256"],
                encoder_cache=cache.metadata, class_order=state["class_order"], labels=labels.tolist(),
                settings=dict(cpu_threads=torch.get_num_threads(), torch=str(torch.__version__), cutoff=.5,
                              top_k=3, margin=2., cap=2, steps=steps, optimizer="AdamW", lr=.00015,
                              projection_decay=.01, head_decay=0.),
                errors=int((logits.argmax(1) != y).sum()), groups=[asdict(g) for g in groups], **pool)
    training = {}
    for name, rules in ARMS.items():
        model.load_state_dict(original)
        stats = refine(model, x, y, groups, rules, seed, steps=steps)
        training[name] = dict(rules=asdict(rules), **stats)
        for key, v in model.state_dict().items():
            if not stats["steps"] or not (key.startswith("dg_projection.") or key == "class_weights"):
                assert torch.equal(v, original[key])
        torch.save(dict(state, model_state_dict=model.state_dict()), dest/f"{name}.pt")
    assert training["all"]["draws"] == training["random"]["draws"]
    source = read(src/"metrics.json")
    stage = source["stages"][0 if base else -1]
    assert len(y) == (stage["training_pool_size"] if pool["pool"]=="current" else stage["replay_samples_after_stage"])
    info.update(source_steps=sum(s["optimizer_steps"] for s in source["stages"][:1 if base else None]),
                source_parameters=run["trainable_parameters"], training=training)
    write(dest/"run.json", info)
    report = evaluate_arms(cache, p, model, state, dest, base, smoke, source, directions, run["arguments"]["pair_count"])
    write(dest/"metrics.json", report)
    scores = report[source["evaluation_split"]]["scores"]
    print(dest, "error / correct groups", sum(g.error for g in groups), sum(not g.error for g in groups),
          *(f'{k} {scores[k]["top1"]:.2%}' for k in ("source", "errors", "all")), flush=True)


def smoke_test(root, cache_path, long_base):
    folder = root/"smoke"
    folder.mkdir(exist_ok=True, parents=True)
    small_cache(folder/"cache", cache_path)
    cache = FeatureCache(folder/"cache")
    for dg in (True, False):
        for replay in (True, False):
            name = ("dg" if dg else "dense")+("-replay" if replay else "-no-replay")
            src = folder/name
            if not src.exists():
                args = configuration(folder/"cache", src, "cpu", 42, 8, "replay", dg, True, patch_only=True)
                args.replay, args.save_base = replay, True
                run_training(args)
            cfg = read(src/"run.json")["arguments"]
            assert (cfg["dg"], cfg["replay"]) == (dg, replay)
            if long_base:
                trial(cache, src, src/"base.pt", folder/"long-base"/name, 42, True, True, steps=20)
            else:
                trial(cache, src, src/"base.pt", folder/"branches"/("base-"+name), 42, True, True)
                trial(cache, src, src/"model.pt", folder/"branches"/name, 42, False, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--previous", type=Path, default=Path("runs/error-groups-controls-20261212"))
    parser.add_argument("--seeds", nargs="+", type=int, help="Omit to run the four-way smoke test.")
    parser.add_argument("--long-base", action="store_true", help="Repeat the base comparison at 20 steps.")
    args = parser.parse_args()
    if not args.seeds:
        smoke_test(args.folder, args.cache, args.long_base)
        raise SystemExit
    cache = FeatureCache(args.cache)
    for seed in args.seeds:
        prev = args.previous/f"seed-{seed}"
        dest = (args.folder/"long-base" if args.long_base else args.folder)/f"seed-{seed}"
        if seed in (42, 73):
            src = Path(read(prev/"rare14"/"run.json")["source"])
            base_path = prev/"base-rare14"/"source.pt"
            for group in (() if args.long_base else ("ce10", "ce14", "dense10")):
                control = Path(read(prev/group/"run.json")["source"])
                trial(cache, control, control/"model.pt", dest/group, seed, False)
        else:
            src = args.folder/"sources"/f"seed-{seed}"/"rare14"
            base_path = src/"base.pt"
        trial(cache, src, base_path, dest/"base-rare14", seed, True, steps=20 if args.long_base else 5)
        if not args.long_base:
            trial(cache, src, src/"model.pt", dest/"rare14", seed, False)
