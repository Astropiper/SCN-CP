"""Compare clean, beak-masked and random-masked queries with a shared memory bank."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_correction import read, BirdClassifier, FeatureCache, make_protocol
from scn_cp.completion import Memory, complete, represent
from scn_cp.replay import ReplayBuffer


def final_replay(cache, protocol, run):
    # Buffer storage is deterministic per class. Its minibatch RNG is independent.
    memory = ReplayBuffer((cache.num_patches+1,cache.feature_dim), run["replay_budget_bytes"],
                          run["arguments"]["seed"])
    for classes in protocol.stages:
        rows = protocol.train_indices[np.isin(cache.labels[protocol.train_indices],classes)]
        memory.update(cache, rows)
    return memory


def stats(scores, y, pairs, original, similarity):
    pred = scores.argmax(1)
    correct = pred == y
    binary, mutual, per_pair = [], [], []
    for a,b in pairs:
        keep = (y==a) | (y==b)
        if not np.any(y==a) or not np.any(y==b):
            continue
        p = scores[keep,a] - scores[keep,b]
        predicts_a = (p > 0) | ((p == 0) & (a < b))
        binary.append(float(np.mean(predicts_a != (y[keep] == a))))
        mutual.append(float(np.mean(pred[keep] == np.where(y[keep] == a, b, a))))
        per_pair.append(float(correct[keep].mean()))
    return dict(n=len(y), top1=float(correct.mean()), pair_count=len(binary),
                binary_error=float(np.mean(binary)), confusion=float(np.mean(mutual)),
                pair_top1=float(np.mean(per_pair)), cosine_to_clean=float(similarity.mean()),
                rescued=int(np.sum(correct & ~original)), damaged=int(np.sum(~correct & original)))


@torch.inference_mode()
def assess(folder, cache, index, masked):
    run, metrics = read(folder / "run.json"), read(folder / "metrics.json")
    cfg = run["arguments"]
    p = make_protocol(cache.labels, cache.is_train, cfg["base_classes"], cfg["classes_per_stage"],
                      cfg["validation_fraction"], cfg["seed"])
    assert cfg["seed"] in index["seeds"] and p.class_order.tolist() == run["class_order"]
    assert run["encoder_cache"] == cache.metadata
    assert index["backbone"]["weights_sha256"] == cache.metadata["weights_sha256"]
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**state["model_args"])
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    replay = final_replay(cache, p, run)
    assert len(replay) == metrics["stages"][-1]["replay_samples_after_stage"] == 1000
    cols = p.class_to_column
    z, parts = zip(*(represent(model,replay.read(np.arange(i, min(i+32,len(replay))))[0])
                     for i in range(0,len(replay),32)))
    bank = Memory(torch.cat(z), torch.cat(parts), torch.from_numpy(cols[replay.labels]), len(p.class_order))
    size = replay.used_bytes
    assert bank.nbytes <= size and np.all(np.bincount(bank.labels.numpy()) == 5)
    del replay, z, parts
    ids = np.asarray([s["row"] for s in index["samples"]])
    assert np.array_equal(cache.image_ids[ids], [s["image_id"] for s in index["samples"]])
    assert not cache.is_train[ids].any() and len(ids) == len(masked) == len(np.unique(ids))
    pairs = [tuple(cols[t["class_ids"]]) for t in metrics["separation"]["pairs"]]
    eligible = np.flatnonzero(np.isin(cols[cache.labels[ids]], np.ravel(pairs)))
    test = p.test_indices
    answer = dict(source_replay_bytes=size, derived_bank_bytes=bank.nbytes, memory_count=len(bank.labels),
                  settings=dict(neighbors=8, iterations=2, temperature=.08, side=index["side"]), cases={})
    clean = []
    for kind in ("full", "beak", "random"):
        results, similarities = {}, {}
        ordered = test if kind=="full" else ids[eligible]
        for start in range(0, len(ordered), 48):
            batch = ordered[start:start+48]
            if kind == "full":
                data = cache.read(batch)
            else:
                data = torch.from_numpy(masked[eligible[start:start+48], int(kind=="random")])
            code, local = represent(model, data)
            if kind == "full":
                clean.append(code)
                reference = code
            else:
                reference = clean_codes[np.searchsorted(test,batch)]
            for method, final in complete(code,local,bank).items():
                results.setdefault(method, []).append(model.classify(final).numpy())
                similarities.setdefault(method, []).append(F.cosine_similarity(final, reference).numpy())
        if kind == "full":
            clean_codes = torch.cat(clean)
        for name, ix in [(kind, np.arange(len(ordered)))] + (
                [("matched_clean", np.searchsorted(test, ids[eligible]))] if kind=="full" else []):
            y = cols[cache.labels[ordered[ix]]]
            direct = np.concatenate(results["direct"])[ix].argmax(1)==y
            answer["cases"][name] = {
                method: stats(np.concatenate(blocks)[ix],y,pairs,direct,np.concatenate(similarities[method])[ix])
                for method,blocks in results.items()
            }
    base = answer["cases"]["full"]["direct"]
    assert abs(base["top1"] - metrics["final_accuracy"]) < .002
    assert abs(base["binary_error"] - metrics["separation"]["pairwise_error_rate"]) < .002
    assert all(case["direct"]["pair_count"] == 25 for case in answer["cases"].values())
    return answer


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--baseline",type=Path,default=Path("runs/dg-correction-20261211"))
    p.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--masked",type=Path,default=Path("artifacts/cub-beak-20261211"))
    p.add_argument("--models",nargs="+",default=["dg-baseline","dg-ce","dg-rare","dg-group","dense-baseline","dense-ce","dense-rare","dense-group"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,73])
    args=p.parse_args()
    index = read(args.masked / "index.json")
    masked = np.load(args.masked / "masked.npy",mmap_mode="r")
    cache = FeatureCache(args.cache)
    evidence = {}
    for seed in args.seeds:
        for name in args.models:
            folder = ((args.baseline / f"seed-{seed}" / name.replace("-baseline", "-ce")) if name.endswith("-baseline")
                      else args.output / f"seed-{seed}" / name)
            result = assess(folder, cache, index, masked)
            evidence.setdefault(name, {})[seed] = result
            print(seed,name,"Top-1 by direct, nearest, CA3, CA3+CA1",flush=True)
            for k, cases in result["cases"].items():
                print(k, cases["direct"]["n"], *(f"{v['top1']:.2%}" for v in cases.values()),flush=True)
    means = {}
    for name, runs in evidence.items():
        sample = next(iter(runs.values()))["cases"]
        means[name] = {case: {method: {key: float(np.mean([r["cases"][case][method][key] for r in runs.values()]))
                                       for key in metrics} for method,metrics in methods.items()}
                       for case,methods in sample.items()}
    for name, runs in evidence.items():
        (args.output / (name+"-completion.json")).write_text(json.dumps(dict(means=means[name], by_seed=runs),
                                                                      indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
