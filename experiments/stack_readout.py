"""Apply matched readout and low-margin controls to the strongest patch-only runs."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from control_margin import swap
from refit_heads import BATCH, digest, evaluate, fit, schedule
from run_constrained import (ARMS, CPU, BirdClassifier, FeatureCache, descriptors, encode, geometry,
                             mine, protocol_for, read, refine, score, training_pool, write)
from scn_cp.metrics import _hard_pairs

ARCHES = ("dg-A", "dense-G")


def load(path):
    return torch.load(path, map_location=CPU, weights_only=True)


def check_source(src, cache, arch, seed, noisy, smoke):
    run, metrics = read(src/"run.json"), read(src/"metrics.json")
    a = run["arguments"]
    assert a["pair_refinement"] == arch[-1] and a["dg"] == arch.startswith("dg")
    assert a.get("patch_noise_std", 0.) == (.05 if noisy else 0.)
    assert metrics["evaluation_split"] == ("validation" if smoke else "test")
    p = protocol_for(cache, run, seed)
    state = load(src/"model.pt")
    assert all(state[k] == run[k] for k in ("class_order", "model_args", "encoder_cache"))
    model = BirdClassifier(**state["model_args"]).eval()
    model.load_state_dict(state["model_state_dict"])
    x, labels, pool = training_pool(cache, p, model, run, False, smoke)
    if not smoke:
        assert a["replay"] and a["epochs"] == 10 and a["batch_size"] == BATCH
        assert len(metrics["stages"]) == 11 and run["trainable_parameters"] == 1822592
        assert pool["replay_bytes"] == 394760000
        for stage in metrics["stages"]:
            phase = stage["pair_refinement"]
            assert phase["steps"] == 40 and phase["draws"] == 1280
            assert phase["parameters"] == (1312768 if a["dg"] else 1722368)
    return run, metrics, p, state, model, x, labels, pool


def train(dest, model, state, x, labels, p, seed, smoke, short, confirm):
    y = p.class_to_column[labels]
    z = encode(model, x)
    pred = model.classify(z).detach().numpy()
    groups = mine(z.numpy(), y, pred, seed)
    correct = pred.argmax(1) == y
    original = state["model_state_dict"]
    epochs = (1, 2) if smoke else (5, 10, 20, 40)
    standard = 2 if smoke else 20
    orders = schedule(seed, len(y), max(epochs))
    records = {}
    branches = ["errors", "margin", "random_correct"]
    if confirm:
        branches = [f"head{min(epochs)}", f"head{standard}"]
    elif not short:
        branches = [*(f"head{n}" for n in epochs), *branches]
    for name in branches:
        model.load_state_dict(original)
        model.zero_grad(set_to_none=True)
        phase = dict(steps=0, draws=0, parameters=0)
        n = min(epochs) if short else standard
        if name.startswith("head"):
            n = int(name[4:])
        else:
            chosen = swap(groups, y, correct, seed, 0) if name=="random_correct" else groups
            phase = refine(model, x, y, chosen, ARMS["errors" if name=="errors" else "margin"], seed)
            if name == "random_correct":
                phase["anchors"] = [g.anchor for g in chosen]
            # Restore the exact same initial head; measure only the effect of the changed projection.
            with torch.no_grad():
                model.class_weights.copy_(original["class_weights"])
        model.zero_grad(set_to_none=True)
        frozen = {k:v.clone() for k,v in model.state_dict().items() if k != "class_weights"}
        head = fit(model, encode(model, x), torch.from_numpy(y), orders[:n], seed, fresh=False)
        assert head["initial_sha256"] == digest(original["class_weights"].numpy())
        assert all(torch.equal(model.state_dict()[k], v) for k,v in frozen.items())
        assert head["steps"] == n*((len(y)+BATCH-1)//BATCH)
        records[name] = dict(phase=phase, head=head, order_sha256=digest(orders[:n]))
        torch.save(dict(state, model_state_dict=model.state_dict()), dest/f"{name}.pt")
    if not confirm:
        assert records["margin"]["phase"]["draws"] == records["random_correct"]["phase"]["draws"]
    return records, [asdict(g) for g in groups]


@torch.no_grad()
def assess(cache, p, model, state, dest, records, metrics, smoke):
    left, right, _ = _hard_pairs(cache, p.validation_indices, BATCH,
                                 metrics["separation"]["pair_count"], "patch-mean")
    pairs = np.column_stack([left, right]).tolist()
    assert pairs == [r["class_ids"] for r in metrics["separation"]["pairs"]]
    results = {}
    for split, rows in (("validation",p.validation_indices), ("test",p.test_indices)):
        if smoke and split == "test":
            continue
        held = descriptors(model, len(rows), lambda idx:cache.read(rows[idx]))
        labels = cache.labels[rows]
        results[split] = {}
        for name in ("original", *records):
            weights = state["model_state_dict"] if name=="original" else load(dest/f"{name}.pt")["model_state_dict"]
            for key,value in weights.items():
                if key != "class_weights" and not key.startswith("dg_projection."):
                    assert torch.equal(state["model_state_dict"][key],value)
            if name != "original":
                assert digest(weights["class_weights"].numpy()) == records[name]["head"]["final_sha256"]
            model.load_state_dict(weights)
            z = encode(model, held)
            logits = torch.cat([model.classify(b) for b in z.split(BATCH)]).numpy()
            stages = metrics["stages"] if split == metrics["evaluation_split"] else None
            values, hits = score(logits, labels, p, pairs, [], len(p.class_order), stages)
            if stages:
                cross = evaluate(model, z, labels, p, pairs, metrics)
                for k in ("top1", "old", "new", "binary", "auc", "confusion", "forgetting"):
                    assert abs(cross["scores"][k] - values["binary_error" if k=="binary" else k]) < 1e-9
                if name == "original":
                    assert values["top1"] == metrics["final_accuracy"]
            results[split][name] = dict(scores=dict(**values, **geometry(z, labels, pairs)), hits=hits,
                                         prediction_sha256=digest(logits.argmax(1)))
    write(dest/"metrics.json", dict(pairs=pairs, **results))
    return results


def trial(cache, src, dest, arch, seed, noisy, smoke=False, legacy=None, short=False, confirm=False):
    run, metrics, p, state, model, x, labels, pool = check_source(src, cache, arch, seed, noisy, smoke)
    dest.mkdir(parents=True, exist_ok=False)
    records, groups = train(dest, model, state, x, labels, p, seed, smoke, short, confirm)
    info = dict(seed=seed, arch=arch, noise=noisy, source=str(src), torch=str(torch.__version__),
                source_sha256=sha256((src/"model.pt").read_bytes()).hexdigest(),
                class_order=run["class_order"], split_sha256=run["split_sha256"], **pool,
                replay_labels=labels.tolist(), groups=groups, training=records, threads=torch.get_num_threads(),
                batch_size=BATCH, optimizer="AdamW", lr=.0003, weight_decay=0.,
                main_steps=sum(s["optimizer_steps"] for s in metrics["stages"]),
                pair_steps=sum(s["pair_refinement"]["steps"] for s in metrics["stages"]))
    write(dest/"run.json", info)
    results = assess(cache, p, model, state, dest, records, metrics, smoke)
    if legacy:
        old = read(legacy/"run.json")
        assert old["source_sha256"] == info["source_sha256"]
        assert old["order_sha256"] == records["head20"]["order_sha256"]
        prev = read(legacy/"metrics.json")["results"]["warm"]
        assert prev["prediction_sha256"] == results["test"]["head20"]["prediction_sha256"]
        print("Historical test predictions matched.", flush=True)
    print(dest, "groups",sum(g["error"] for g in groups), len(groups),
          " ".join(f'{name}={r["scores"]["top1"]:.3%}' for name,r in results["validation"].items()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--old", type=Path, default=Path("runs/patch-only-20261212"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Omit for the four smoke controls.")
    parser.add_argument("--arch", choices=ARCHES, nargs="+", default=ARCHES)
    parser.add_argument("--noise", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--short", action="store_true", help="Repeat the three group controls at five head epochs.")
    mode.add_argument("--confirm", action="store_true", help="Run only the fixed five- and twenty-epoch heads.")
    args = parser.parse_args()
    if not args.seeds:
        cache = FeatureCache(args.old/"pairs/smoke/cache")
        for arch in ARCHES:
            for replay in ("replay","no-replay"):
                source = args.root/"smoke"/f"{arch}-{replay}"
                checks = "checks-confirm" if args.confirm else ("checks-short" if args.short else "checks")
                trial(cache,source,args.root/checks/source.name,arch,42,True,smoke=True,
                      short=args.short,confirm=args.confirm)
    else:
        cache = FeatureCache(args.cache)
        for seed in args.seeds:
            for arch in args.arch:
                rel = Path(f"seed-{seed}")/arch
                variant = "noise" if args.noise else "clean"
                path = args.root/variant/rel
                legacy = None
                if seed in (42,73) and not args.noise:
                    path, legacy = args.old/"pairs"/rel, args.old/"heads"/rel
                trial(cache,path,args.root/("short" if args.short else "heads")/variant/rel,arch,seed,
                      args.noise,legacy=None if args.short else legacy,short=args.short,confirm=args.confirm)
