"""Reconstruct the training pool and rescore saved branches in batches of raw tokens."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_constrained import (ARMS, CPU, BirdClassifier, FeatureCache, geometry, on_pairs, protocol_for,
                             read, score, training_pool, write)
from scn_cp.metrics import _hard_pairs


@torch.no_grad()
def check(path, cache):
    info, report = read(path/"run.json"), read(path/"metrics.json")
    run = read(Path(info["source"])/"run.json")
    p = protocol_for(cache, run, info["seed"])
    original = Path(info["checkpoint"])
    assert sha256(original.read_bytes()).hexdigest() == info["checkpoint_sha256"]
    seen = len(info["class_order"])
    assert seen == (100 if info["base"] else 200)
    models = {}
    for arm in ("source", *ARMS):
        ck = torch.load(original if arm == "source" else path/f"{arm}.pt", map_location=CPU, weights_only=True)
        assert ck["encoder_cache"] == cache.metadata and ck["class_order"] == p.class_order[:seen].tolist()
        model = BirdClassifier(**ck["model_args"]).eval()
        model.load_state_dict(ck["model_state_dict"])
        models[arm] = model
        if arm != "source":
            for key, value in model.state_dict().items():
                if not key.startswith("dg_projection.") and key != "class_weights":
                    assert torch.equal(models["source"].state_dict()[key], value)
    src = models["source"]
    x, labels, pool = training_pool(cache, p, src, run, info["base"], False)
    assert labels.tolist() == info["labels"] and all(info[k] == v for k,v in pool.items())
    y = p.class_to_column[labels]
    z = torch.cat([src.compete(F.softplus(src.dg_projection(b))) for b in x.split(32)])
    logits = src.classify(z).numpy()
    pred = logits.argmax(1)
    assert (pred != y).sum() == info["errors"]
    for g in info["groups"]:
        i, a, b = g["anchor"], g["a"], g["b"]
        assert y[i] == a != b
        rival = logits[i].copy()
        rival[a] = -np.inf
        assert rival.argmax() == b and g["error"] == (pred[i] != a)
        assert g["error"] or 0 <= logits[i,a]-logits[i,b] <= info["settings"]["margin"]
        own = np.flatnonzero((y == a) & (pred == a) & (np.arange(len(y)) != i))
        if len(own):
            assert g["reference"] in own
            assert (z[own] @ z[i]).max() - z[g["reference"]] @ z[i] < 1e-5
        else:
            assert g["reference"] is None
        rows = np.flatnonzero(y == b)
        sim = (z[rows] @ z[i]).numpy()
        near = np.sort(sim[sim > info["settings"]["cutoff"]])[::-1][:3]
        np.testing.assert_allclose(near, g["cosine"], atol=1e-6)
        for key in ("neighbors", "random"):
            assert len(near) == len(set(g[key])) and (y[g[key]] == b).all()
        np.testing.assert_allclose(z[g["neighbors"]] @ z[i], near, atol=1e-6)
    valid = p.validation_indices[p.class_to_column[cache.labels[p.validation_indices]] < seen]
    l, r, _ = _hard_pairs(cache, valid, 32, 25, "patch-mean")
    np.testing.assert_array_equal(np.column_stack((l, r)), report["fixed_pairs"])
    rows = p.test_indices[p.class_to_column[cache.labels[p.test_indices]] < seen]
    # The descriptor parameters were checked above. Share only their output within each batch.
    scores = {a: [] for a in models}
    features = {a: [] for a in ("source", "errors", "margin", "all")}
    for start in range(0, len(rows), 32):
        block = src.descriptors(cache.read(rows[start:start+32]))
        for arm, model in models.items():
            codes = model.compete(F.softplus(model.dg_projection(block)))
            scores[arm].append(model.classify(codes))
            if arm in features:
                features[arm].append(codes)
    check = {}
    test_labels = cache.labels[rows]
    pair_errors = {
        (a, b): dict(pair=[cache.class_names[a], cache.class_names[b]],
                     n=int(np.isin(test_labels, (a, b)).sum()))
        for a, b in report["fixed_pairs"]
    }
    for arm in scores:
        output = torch.cat(scores[arm]).numpy()
        values, hits = score(output, test_labels, p, report["fixed_pairs"], report["directions"], seen)
        for pair, metrics in on_pairs(output, p.class_to_column, test_labels, pair_errors).items():
            pair_errors[pair][arm] = metrics["binary_error"]
        assert hits == report["test"]["hits"][arm]
        assert all(abs(v-report["test"]["scores"][arm][key]) < 1e-9 for key, v in values.items())
        check[arm] = dict(top1=values["top1"], binary=values["binary_error"], auc=values["auc"],
                          confusion=values["confusion"], predictions=sha256(output.argmax(1).tobytes()).hexdigest())
    write(path/"crosscheck.json", check)
    write(path/"pair-errors.json", list(pair_errors.values()))
    # Swap already trained modules without fitting or selecting a new head.
    targets = sorted({tuple(sorted(d)) for d in report["directions"]})
    probe = {}
    for name, blocks in features.items():
        local = {}
        for tag, head, inputs in (("original_head", src, blocks), ("original_projection", models[name], features["source"])):
            logits = torch.cat([head.classify(v) for v in inputs]).numpy()
            values, _ = score(logits, cache.labels[rows], p, report["fixed_pairs"], report["directions"], seen)
            local.update({tag+"_"+k:v for k,v in values.items()})
        if targets:
            local.update({"target_"+k:v for k,v in geometry(torch.cat(blocks), cache.labels[rows], targets).items()})
        probe[name] = local
    write(path/"probe.json", probe)
    print("Verified", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    for path in sorted(args.folder.glob("seed-*/*/metrics.json")):
        if args.seeds is None or int(path.parents[1].name.split("-")[1]) in args.seeds:
            check(path.parent, cache)
