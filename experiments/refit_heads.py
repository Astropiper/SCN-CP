"""Refit the shared cosine readout on a fixed, class-balanced final replay bank."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run_correction import BirdClassifier, FeatureCache, make_protocol, read, small_cache
from run_pairs import trial
from evaluate_completion import final_replay
from scn_cp.metrics import _hard_pairs
from scn_cp.train import _forgetting
from summarize_baselines import means
from summarize_correction import on_pairs
from summarize_pairs import split_pairs


SOURCES = ("D", "base", "G", "A", "B", "C")
HEADS = ("original", "warm", "fresh")
ARCHES = ("dg", "dense")
BATCH = 32


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def schedule(seed, n, epochs):
    rng = np.random.default_rng([seed, 604])
    return np.stack([rng.permutation(n) for _ in range(epochs)])


@torch.no_grad()
def encode(model, n, reader):
    return torch.cat([model.encode(reader(np.arange(i, min(i+BATCH, n)))) for i in range(0, n, BATCH)])


def fit(model, codes, targets, batches, seed, fresh):
    """All feature parameters are frozen and never passed to the optimizer."""
    model.eval().requires_grad_(False)
    w = model.class_weights
    if fresh:
        w.normal_(std=.02, generator=torch.Generator().manual_seed(seed+14007))
    initial = digest(w.numpy())
    w.requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=.0003, weight_decay=0.)
    history = []
    for order in batches:
        total = 0.
        for start in range(0, len(order), BATCH):
            idx = order[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.classify(codes[idx]), targets[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(idx)
        with torch.no_grad():
            pred = model.classify(codes).argmax(1)
            history.append(dict(loss=total/len(order), accuracy=float((pred == targets).float().mean())))
    assert all(p.grad is None for n,p in model.named_parameters() if n != "class_weights")
    return dict(initial_sha256=initial, final_sha256=digest(w.detach().numpy()), history=history,
                parameters=w.numel(), steps=int(opt.state[w]["step"]), draws=int(batches.size))


@torch.no_grad()
def evaluate(model, z, labels, protocol, pairs, source):
    logits = torch.cat([model.classify(batch) for batch in z.split(BATCH)]).numpy()
    y = protocol.class_to_column[labels]
    pred = logits.argmax(axis=1)
    correct = pred == y
    stages = source["stages"]
    boundary = stages[-1]["first_new_column"]
    old = y < boundary
    class_acc = (np.bincount(y, weights=correct) / np.bincount(y)).tolist()
    last = dict(stages[-1], class_accuracy=class_acc)
    pair_rows = list(on_pairs(logits, protocol.class_to_column, labels, pairs).values())
    stats = means(pair_rows)
    strata = split_pairs(logits, labels, pairs, protocol.class_to_column, boundary, pair_rows)
    scores = dict(top1=float(correct.mean()), old=float(correct[old].mean()), new=float(correct[~old].mean()),
                  forgetting=_forgetting(stages[:-1]+[last]), binary=stats["binary_error"],
                  confusion=stats["confusion"], hard_top1=stats["hard_top1"], auc=stats["auc"],
                  predicted_new=float(np.mean(pred >= boundary)))
    return dict(scores=scores, strata=strata, pair_rows=pair_rows, class_accuracy=class_acc,
                prediction_sha256=digest(pred))


def verify_source(run, reference, cache, protocol, seed):
    assert run["encoder_cache"] == cache.metadata and run["class_order"] == protocol.class_order.tolist()
    assert run["arguments"]["seed"] == seed and run["device"] == "cpu"
    for key in ("class_order", "stages", "optimizer", "split_sha256", "split_sizes", "replay_budget_bytes",
                "trainable_parameters", "torch_version", "device", "encoder_cache"):
        assert run[key] == reference[key], key
    ignored = {"command", "dg", "pair_refinement", "cache", "output"}
    for key in set(run["arguments"]) | set(reference["arguments"]):
        if key not in ignored:
            assert run["arguments"][key] == reference["arguments"][key], key
    for key, rows in (("train", protocol.train_indices), ("validation", protocol.validation_indices),
                      ("test", protocol.test_indices)):
        arr = np.column_stack([cache.image_ids[rows], cache.labels[rows]]).astype("<i8")
        assert run["split_sha256"][key] == digest(arr)


def process(src, dest, cache, reference, protocol, memory, seed, smoke=False):
    start = perf_counter()
    run, m = read(src/"run.json"), read(src/"metrics.json")
    verify_source(run, reference, cache, protocol, seed)
    ck = torch.load(src/"model.pt", map_location="cpu", weights_only=True)
    assert all(ck[k] == run[k] for k in ("class_order","encoder_cache","model_args"))
    model = BirdClassifier(**ck["model_args"]).eval()
    model.load_state_dict(ck["model_state_dict"])
    assert model.active_units == run["active_units"]
    assert len(memory) == m["stages"][-1]["replay_samples_after_stage"]
    assert memory.used_bytes == m["stages"][-1]["replay_bytes_after_stage"] <= run["replay_budget_bytes"]
    if len(memory):
        labels = memory.labels
        train_z = encode(model, len(memory), lambda idx: memory.read(idx)[0])
        if not smoke:
            assert len(memory) == 1000 and np.all(np.bincount(labels, minlength=200) == 5)
    else:
        # No-replay smoke test: only the last arriving species are accessible.
        assert smoke and not run["arguments"]["replay"]
        rows = protocol.train_indices[np.isin(cache.labels[protocol.train_indices], protocol.stages[-1])]
        labels = cache.labels[rows]
        train_z = encode(model, len(rows), lambda idx: cache.read(rows[idx]))
    targets = torch.from_numpy(protocol.class_to_column[labels])
    orders = schedule(seed, len(targets), 2 if smoke else 20)
    assert not train_z.requires_grad
    left, right, _ = _hard_pairs(cache, protocol.validation_indices, BATCH, run["arguments"]["pair_count"],
                                 run["arguments"].get("pair_feature", "cls"))
    pairs = [(int(a),int(b)) for a,b in zip(left,right)]
    assert [list(pair) for pair in pairs] == [p["class_ids"] for p in m["separation"]["pairs"]]
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(source=str(src), source_sha256=hashlib.sha256((src/"model.pt").read_bytes()).hexdigest(),
                encoder_cache=cache.metadata, seed=seed, class_order=run["class_order"], split_sha256=run["split_sha256"],
                device="cpu", torch_version=str(torch.__version__), active_units=model.active_units,
                descriptor_source=model.descriptor_source, pair_feature=run["arguments"].get("pair_feature", "cls"),
                pair_source=run["arguments"].get("pair_refinement","base"), training_source="final_replay" if len(memory) else "last_stage",
                training_classes=np.bincount(labels,minlength=len(protocol.class_order)).tolist(),
                replay_bytes=memory.used_bytes, epochs=len(orders), batch_size=BATCH, order_sha256=digest(orders),
                learning_rate=.0003, weight_decay=0., optimizer="AdamW", objective="seen-class cross-entropy",
                init_seed=seed+14007, trainable=["class_weights"], pairs=pairs, source_steps=sum(
                    int(np.ceil(s["training_pool_size"]/run["arguments"]["batch_size"]))*s["epochs_trained"]+
                    s.get("pair_refinement",{}).get("steps",0) for s in m["stages"]))
    write(dest/"run.json", meta)
    trained = {}
    for name in ("warm", "fresh"):
        model.load_state_dict(ck["model_state_dict"])
        trained[name] = fit(model, train_z, targets, orders, seed, fresh=name=="fresh")
        assert all(torch.equal(v,ck["model_state_dict"][k]) for k,v in model.state_dict().items() if k!="class_weights")
        assert trained[name]["initial_sha256"] != trained[name]["final_sha256"]
        torch.save(dict(ck,model_state_dict=model.state_dict()), dest/(name+".pt"))
    # Training decisions are fixed before reading the evaluation split.
    idx = protocol.validation_indices if smoke else protocol.test_indices
    assert m["evaluation_split"] == ("validation" if smoke else "test")
    test_z = encode(model, len(idx), lambda rows: cache.read(idx[rows]))
    labels = cache.labels[idx]
    results = {}
    for name in HEADS:
        state = ck if name == "original" else torch.load(dest/(name+".pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        assert all(torch.equal(v,ck["model_state_dict"][k]) for k,v in model.state_dict().items() if k!="class_weights")
        if name != "original":
            assert digest(model.class_weights.detach().numpy()) == trained[name]["final_sha256"]
        results[name] = evaluate(model, test_z, labels, protocol, pairs, m)
    before = results["original"]["scores"]
    assert abs(before["top1"]-m["final_accuracy"]) < 1e-10
    assert abs(before["forgetting"]-m["old_class_forgetting"]) < 1e-10
    for metric, key in (("binary","pairwise_error_rate"),("confusion","cross_species_confusion_rate"),("auc","pairwise_auc")):
        assert abs(before[metric]-m["separation"][key]) < 1e-10
    write(dest/"metrics.json", dict(evaluation_split=m["evaluation_split"], count=len(idx), training=trained,
                                   frozen_identical=True, results=results, seconds=perf_counter()-start))
    print(dest, "  ".join(f'{n} {v["scores"]["top1"]:.2%} / {v["scores"]["binary"]:.2%}'
                           for n,v in results.items()), flush=True)


def make_pool(cache, run):
    args = run["arguments"]
    protocol = make_protocol(cache.labels, cache.is_train, args["base_classes"], args["classes_per_stage"],
                             args["validation_fraction"], args["seed"])
    return protocol, final_replay(cache, protocol, run)


def smoke_test(root, cache_path, patch_only=False):
    folder = root/"smoke"
    folder.mkdir(parents=True, exist_ok=True)
    small_cache(folder/"cache", cache_path)
    cache = FeatureCache(folder/"cache")
    for replay in (True,False):
        for arch in ARCHES:
            key = arch+("-replay" if replay else "-no-replay")
            src = folder/"sources"/key
            trial(folder/"cache", src, 42, arch, "D", replay, True, patch_only=patch_only)
            run = read(src/"run.json")
            p, memory = make_pool(cache, run)
            process(src, folder/key, cache, run, p, memory, 42, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--paired", type=Path, default=Path("runs/pair-refinement-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,73])
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--patch-only", action="store_true", help="Require patch-only training sources.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    smoke_test(args.output, args.cache, patch_only=args.patch_only)
    if args.smoke_only:
        return
    cache = FeatureCache(args.cache)
    for seed in args.seeds:
        folder = f"seed-{seed}"
        reference = read(args.baseline/folder/"replay-dg/run.json")
        assert (reference["model_args"].get("descriptor_source") == "patch-only") == args.patch_only
        p, memory = make_pool(cache, reference)
        for variant in SOURCES:
            for arch in ARCHES:
                name = f"{arch}-{variant}"
                src = args.baseline/folder/f"replay-{arch}" if variant=="base" else args.paired/folder/name
                cfg = read(src/"run.json")["arguments"]
                assert cfg.get("pair_refinement","base")==variant and cfg["dg"]==(arch=="dg")
                process(src, args.output/folder/name, cache, reference, p, memory, seed)
        del memory


if __name__ == "__main__":
    main()
