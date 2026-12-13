"""Compare final DG projections under the same class-balanced replay readout."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from refit_heads import BATCH, digest, evaluate, fit, schedule
from run_constrained import (CPU, BirdClassifier, FeatureCache, descriptors, encode, protocol_for,
                             read, score, training_pool, write)
from run_error_groups import separate
from scn_cp.pairwise import current_groups


def load(path):
    return torch.load(path, map_location=CPU, weights_only=True)


def compare(folder, dest, cache, smoke=False, previous=None):
    info, report = read(folder/"run.json"), read(folder/"metrics.json")
    seed, src, ck = info["seed"], Path(info["source"]), Path(info["checkpoint"])
    assert not info["base"] and sha256(ck.read_bytes()).hexdigest() == info["checkpoint_sha256"]
    run, metrics = read(src/"run.json"), read(src/"metrics.json")
    p = protocol_for(cache, run, seed)
    state = load(ck)
    original = state["model_state_dict"]
    assert state["class_order"] == info["class_order"] == run["class_order"]
    assert report["fixed_pairs"] == [r["class_ids"] for r in metrics["separation"]["pairs"]]
    model = BirdClassifier(**state["model_args"]).eval()
    model.load_state_dict(original)
    x, labels, pool = training_pool(cache, p, model, run, False, smoke)
    assert labels.tolist() == info["labels"] and all(info[k] == v for k,v in pool.items())
    y = p.class_to_column[labels]
    seen = len(p.class_order)
    z = encode(model, x)
    logits = model.classify(z).detach().numpy()
    near, random = current_groups(z.numpy(), y, logits, .50, 3, np.random.default_rng([seed, 917]))
    assert [r[0] for r in near] == [g["anchor"] for g in info["groups"] if g["error"]]
    orders = schedule(seed, len(y), 2 if smoke else 20)
    dest.mkdir(parents=True, exist_ok=False)
    training = {}
    # Reset every arm to the same source head, except the explicit warm-start check.
    for arm in ("head", "random_binary", "near_binary", "errors", "margin", "all", "margin_warm"):
        model.load_state_dict(original)
        model.requires_grad_(True).zero_grad(set_to_none=True)
        if arm in ("head", "random_binary", "near_binary"):
            method = {"head":"unchanged", "random_binary":"random", "near_binary":"binary"}[arm]
            phase = separate(model, x, y, seen, method, random if method=="random" else near, seed)
        else:
            name = "margin" if arm == "margin_warm" else arm
            branch = load(folder/f"{name}.pt")
            assert branch["class_order"] == state["class_order"]
            model.load_state_dict(branch["model_state_dict"])
            if arm != "margin_warm":
                with torch.no_grad():
                    model.class_weights.copy_(original["class_weights"])
            phase = {k:info["training"][name][k] for k in ("parameters", "steps", "draws")}
        model.zero_grad(set_to_none=True)
        before = encode(model, x)
        head = fit(model, before, torch.from_numpy(y), orders, seed, fresh=False)
        assert arm == "margin_warm" or head["initial_sha256"] == digest(original["class_weights"].numpy())
        assert torch.equal(before, encode(model, x))
        assert all(torch.equal(v, original[k]) for k,v in model.state_dict().items()
                   if k != "class_weights" and not k.startswith("dg_projection."))
        if not smoke:
            assert head["parameters"] == 409600 and head["steps"] == 640 and head["draws"] == 20000
        training[arm] = dict(separation=phase, head=head)
        torch.save(dict(state, model_state_dict=model.state_dict()), dest/f"{arm}.pt")
    write(dest/"run.json", dict(seed=seed, branches=str(folder), source=str(src),
          checkpoint_sha256=info["checkpoint_sha256"], class_order=state["class_order"],
          split_sha256=run["split_sha256"], **pool, order_sha256=digest(orders), training=training,
          batch_size=BATCH, epochs=len(orders), optimizer="AdamW", lr=.0003, weight_decay=0.,
          torch=str(torch.__version__), threads=torch.get_num_threads()))
    results = {}
    for split, rows in (("validation", p.validation_indices), ("test", p.test_indices)):
        if smoke and split == "test":
            continue
        held = descriptors(model, len(rows), lambda idx: cache.read(rows[idx]))
        results[split] = {}
        for arm in ("source", "margin_direct", *training):
            if arm == "source":
                weights = original
            elif arm == "margin_direct":
                weights = load(folder/"margin.pt")["model_state_dict"]
            else:
                weights = load(dest/f"{arm}.pt")["model_state_dict"]
                assert digest(weights["class_weights"].numpy()) == training[arm]["head"]["final_sha256"]
            model.load_state_dict(weights)
            codes = encode(model, held)
            out = torch.cat([model.classify(b) for b in codes.split(BATCH)]).detach().numpy()
            stages = metrics["stages"] if split == metrics["evaluation_split"] else None
            scores, hits = score(out, cache.labels[rows], p, report["fixed_pairs"], report["directions"], seen, stages)
            if arm in ("margin_direct", "source"):
                assert hits == report[split]["hits"]["margin" if arm=="margin_direct" else "source"]
            if stages:
                check = evaluate(model, codes, cache.labels[rows], p, report["fixed_pairs"], metrics)
                for k in ("top1", "old", "new", "forgetting", "auc", "confusion", "binary"):
                    assert abs(check["scores"][k]-scores["binary_error" if k=="binary" else k]) < 1e-9
                if previous and arm in ("head", "random_binary", "near_binary"):
                    legacy = {"head":"unchanged", "random_binary":"random", "near_binary":"binary"}[arm]
                    old = read(previous/"run.json")
                    assert old["source_sha256"] == info["checkpoint_sha256"]
                    assert old["readout"]["order_sha256"] == digest(orders)
                    stored = read(previous/"metrics.json")["results"][legacy]
                    assert stored["prediction_sha256"] == check["prediction_sha256"]
            results[split][arm] = scores
    write(dest/"metrics.json", results)
    print(dest, " ".join(f'{a}={v["top1"]:.3%}' for a,v in results[metrics["evaluation_split"]].items()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--branches", type=Path, default=Path("runs/constrained-groups-20261212"))
    parser.add_argument("--previous", type=Path, default=Path("runs/error-groups-controls-20261212"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Omit to check the four small-cache controls.")
    args = parser.parse_args()
    if not args.seeds:
        cache = FeatureCache(args.branches/"smoke"/"cache")
        for name in ("dg-replay", "dense-replay", "dg-no-replay", "dense-no-replay"):
            compare(args.branches/"smoke"/"branches"/name, args.out/"smoke"/name, cache, smoke=True)
    else:
        cache = FeatureCache(args.cache)
        for seed in args.seeds:
            folder = Path(f"seed-{seed}")/"rare14"
            compare(args.branches/folder, args.out/f"seed-{seed}", cache,
                    previous=args.previous/folder if seed in (42, 73) else None)
