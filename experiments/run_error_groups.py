"""Post-training separation of remaining replay errors, followed by a common frozen-code readout."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from refit_heads import (BATCH, BirdClassifier, FeatureCache, digest, evaluate, fit, make_pool,
                         means, read, schedule, small_cache, verify_source, write)
from run_baselines import configuration, run_training
from scn_cp.metrics import _hard_pairs
from scn_cp.pairwise import current_groups, optimize, settings
from summarize_correction import on_pairs


# Each arm starts from the same checkpoint. Methods ending in "-direct" skip the readout refit.
ARMS = ("unchanged", "full", "binary", "random", "head-direct", "random-direct")
CPU = torch.device("cpu")


@torch.no_grad()
def descriptors(model, n, reader):
    return torch.cat([model.descriptors(reader(np.arange(i, min(i+BATCH, n))))
                      for i in range(0, n, BATCH)])


@torch.no_grad()
def encode(model, x):
    return torch.cat([model.compete(F.softplus(model.dg_projection(block))) for block in x.split(BATCH)])


def geometry(z, labels, pairs):
    """Match evaluate_separation: deduplicate within-class terms, average between by pair."""
    def components(codes):
        centers, within = {}, []
        for c in sorted({c for pair in pairs for c in pair}):
            v = codes[labels == c].double()
            centers[c] = v.mean(0)
            if len(v) > 1:
                within.append(float((v @ v.T).sum() - v.square().sum()) / (len(v)*(len(v)-1)))
        between = [float(centers[a] @ centers[b]) for a, b in pairs]
        return float(np.mean(within)), float(np.mean(between))

    w, b = components(z)
    stats = dict(within=w, between=b, gap=w-b)
    k = int(z[0].count_nonzero())
    if k < z.shape[1]:
        ow, ob = components(z.ne(0))
        stats.update(within_overlap=ow/k, between_overlap=ob/k)
    return stats


@torch.no_grad()
def assess(model, z, labels, protocol, pairs, targeted, source, train_z, y, events):
    result = evaluate(model, z, labels, protocol, pairs, source)
    result["scores"].update(geometry(z, labels, pairs))
    result["scores"]["stage_top1"] = float(np.mean(
        [s["accuracy"] for s in source["stages"][:-1]] + [result["scores"]["top1"]]))
    if targeted:
        logits = model.classify(z).numpy()
        rows = on_pairs(logits, protocol.class_to_column, labels, targeted)
        result["target"] = dict(**means(list(rows.values())), **geometry(z, labels, targeted))
        result["target_rows"] = [dict(class_ids=list(p), **v) for p, v in rows.items()]
        pred = model.classify(train_z).argmax(1).numpy()
        result["anchors_correct"] = sum(int(pred[i] == y[i]) for i, *_ in events)
        result["anchor_rival_cosine"] = float(np.mean(
            [float((train_z[neighbors] @ train_z[i]).mean()) for i, _, neighbors, *_ in events]))
    return result


def separate(model, x, y, seen, arm, events, seed):
    if not events or arm == "unchanged":
        return dict(steps=0, parameters=0, draws=0)
    binary = arm in ("binary", "random")
    cfg = settings("D" if binary else "G")
    if binary:
        cfg["scope"] = "auxiliary"
    elif arm == "head-direct":
        cfg["scope"] = "head"
    cfg.update(anchors=len(events), selection="current errors only",
               sampling="random" if arm.startswith("random") else "nearest",
               refresh="once from source training predictions")
    phase = optimize(model, x, y, seen, events, cfg, np.random.default_rng([seed, 918]))
    assert phase["exposures"] == [cfg["rounds"]]*len(events)
    phase.update(config=cfg, draws=cfg["rounds"]*sum(1+len(e[2]) for e in events))
    return phase


def train_arms(dest, ck, model, x, y, near, random, orders, seed):
    original = ck["model_state_dict"]
    seen = len(original["class_weights"])
    training = {}
    for arm in ARMS:
        model.load_state_dict(original)
        model.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        events = random if arm.startswith("random") else near
        phase = separate(model, x, y, seen, arm, events, seed)
        training[arm] = dict(separation=phase)
        for key, value in model.state_dict().items():
            changes_code = key.startswith("dg_projection.") and arm not in ("unchanged", "head-direct")
            changes_head = key == "class_weights" and arm in ("full", "head-direct", "random-direct")
            if not (changes_code or changes_head):
                assert torch.equal(value, original[key])
        if arm.endswith("-direct"):
            torch.save(dict(ck, model_state_dict=model.state_dict()), dest/f"{arm}.pt")
            continue
        # Preserve the direct result, then isolate the effect of the projection with a common head.
        if arm == "full":
            torch.save(dict(ck, model_state_dict=model.state_dict()), dest/"full-direct.pt")
            with torch.no_grad():
                model.class_weights.copy_(original["class_weights"])
        model.zero_grad(set_to_none=True)
        frozen = {k: v.clone() for k, v in model.state_dict().items() if k != "class_weights"}
        head = fit(model, encode(model, x), torch.from_numpy(y), orders, seed, fresh=False)
        assert head["initial_sha256"] == digest(original["class_weights"].numpy())
        assert all(torch.equal(model.state_dict()[k], v) for k, v in frozen.items())
        training[arm]["head"] = head
        torch.save(dict(ck, model_state_dict=model.state_dict()), dest/f"{arm}.pt")
    return training


def trial(src, dest, cache, seed, cutoff, smoke=False):
    run, metrics = read(src/"run.json"), read(src/"metrics.json")
    args = run["arguments"]
    assert args["descriptor_source"] == "patch-only" and args["pair_feature"] == "patch-mean"
    assert metrics["evaluation_split"] == ("validation" if smoke else "test")
    assert not args["spike_steps"] and not args["adaptive_sampling"] and not args["adaptive_stopping"]
    protocol, bank = make_pool(cache, run)
    verify_source(run, run, cache, protocol, seed)
    ck = torch.load(src/"model.pt", map_location=CPU, weights_only=True)
    assert all(ck[k] == run[k] for k in ("class_order", "model_args", "encoder_cache"))
    model = BirdClassifier(**ck["model_args"]).eval()
    original = ck["model_state_dict"]
    model.load_state_dict(original)
    assert len(bank) == metrics["stages"][-1]["replay_samples_after_stage"]
    assert bank.used_bytes == metrics["stages"][-1]["replay_bytes_after_stage"] <= run["replay_budget_bytes"]
    if args["replay"]:
        labels = bank.labels
        x = descriptors(model, len(bank), lambda rows: bank.read(rows)[0])
    else:
        assert smoke
        rows = protocol.train_indices
        rows = rows[np.isin(cache.labels[rows], protocol.stages[-1])]
        labels = cache.labels[rows]
        x = descriptors(model, len(rows), lambda idx: cache.read(rows[idx]))
    if not smoke:
        assert np.all(np.bincount(labels, minlength=200) == 5) and len(bank) == 1000
    y = protocol.class_to_column[labels]
    z = encode(model, x)
    scores = model.classify(z).detach().numpy()
    near, random = current_groups(z.numpy(), y, scores, cutoff, 3, np.random.default_rng([seed, 917]))
    targeted = sorted({tuple(sorted((int(labels[i]), int(protocol.class_order[b])))) for i, b, *_ in near})
    orders = schedule(seed, len(y), 2 if smoke else 20)
    dest.mkdir(parents=True, exist_ok=False)
    groups = []
    for (i, b, neighbors, margin, sim), (_, _, control, _, rand_sim) in zip(near, random, strict=True):
        assert scores[i].argmax() == b != y[i] and (y[neighbors] == b).all() and (y[control] == b).all()
        assert (sim > cutoff).all() and len(neighbors) == len(control)
        groups.append(dict(anchor=i, true_class=int(labels[i]), rival_class=int(protocol.class_order[b]),
                           margin=margin, neighbors=neighbors.tolist(), cosine=sim.tolist(),
                           random=control.tolist(), random_cosine=rand_sim.tolist()))
    info = dict(source=str(src), source_sha256=hashlib.sha256((src/"model.pt").read_bytes()).hexdigest(),
                source_steps=sum(s["optimizer_steps"] for s in metrics["stages"]),
                source_parameters=run["trainable_parameters"], class_order=run["class_order"],
                encoder_cache=cache.metadata, split_sha256=run["split_sha256"], seed=seed,
                device="cpu", torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                training_source="final_replay" if len(bank) else "current_stage_only",
                replay_bytes=bank.used_bytes, training_count=len(y), training_labels=labels.tolist(),
                remaining_errors=int((scores.argmax(1) != y).sum()), cutoff_exclusive=cutoff,
                groups=groups, target_pairs=targeted, readout=dict(
                    initial="source classifier", batch_size=BATCH, epochs=len(orders),
                    order_sha256=digest(orders), optimizer="AdamW", lr=.0003, weight_decay=0.))
    training = train_arms(dest, ck, model, x, y, near, random, orders, seed)
    write(dest/"run.json", dict(info, training=training))

    # All decisions and checkpoints are fixed before any held-out features are read.
    left, right, _ = _hard_pairs(cache, protocol.validation_indices, BATCH, args["pair_count"], "patch-mean")
    pairs = [(int(a), int(b)) for a, b in zip(left, right)]
    assert [list(p) for p in pairs] == [r["class_ids"] for r in metrics["separation"]["pairs"]]
    idx = protocol.validation_indices if smoke else protocol.test_indices
    held = descriptors(model, len(idx), lambda rows: cache.read(idx[rows]))
    results = {}
    for name in ("source", "full-direct", *ARMS):
        state = ck if name == "source" else torch.load(dest/f"{name}.pt", map_location=CPU, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        if name in ARMS and "head" in training[name]:
            assert digest(model.class_weights.detach().numpy()) == training[name]["head"]["final_sha256"]
        results[name] = assess(model, encode(model, held), cache.labels[idx], protocol, pairs, targeted,
                               metrics, encode(model, x), y, near)
    before = results["source"]["scores"]
    assert before["top1"] == metrics["final_accuracy"]
    for key, stored in (("binary", "pairwise_error_rate"), ("auc", "pairwise_auc"),
                        ("gap", "cosine_gap"), ("confusion", "cross_species_confusion_rate")):
        assert abs(before[key]-metrics["separation"][stored]) < 1e-7, (src, key)
    write(dest/"metrics.json", dict(evaluation_split=metrics["evaluation_split"], count=len(idx),
                                    fixed_pairs=pairs, results=results))
    print(dest, f'{len(near)}/{info["remaining_errors"]} groups, {len(targeted)} pairs',
          "  ".join(f'{k} {v["scores"]["top1"]:.2%}' for k, v in results.items()), flush=True)


def smoke_test(root, cache_path, cutoff):
    folder = root/"smoke"
    folder.mkdir(parents=True, exist_ok=False)
    small_cache(folder/"cache", cache_path)
    cache = FeatureCache(folder/"cache")
    for dg in (True, False):
        for replay in (True, False):
            name = ("dg" if dg else "dense") + ("-replay" if replay else "-no-replay")
            src = folder/"sources"/name
            args = configuration(folder/"cache", src, "cpu", 42, 8, "replay", dg, True, patch_only=True)
            args.replay = replay
            run_training(args)
            trial(src, folder/name, cache, 42, cutoff, smoke=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--baseline", type=Path, default=Path("runs/patch-only-20261212/baselines"))
    p.add_argument("--rare", type=Path, default=Path("runs/rare-activation-20261212"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    p.add_argument("--cutoff", type=float, default=.50)
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not 0 <= args.cutoff <= 1:
        p.error("Use distinct seeds and a cosine cutoff in [0, 1]")
    smoke_test(args.output, args.cache, args.cutoff)
    if args.smoke_only:
        return
    cache = FeatureCache(args.cache)
    for seed in args.seeds:
        folder = f"seed-{seed}"
        base = args.baseline/folder
        rare = args.rare/folder
        reference = read(base/"replay-dg/run.json")
        for name, src in (("rare14", rare/"rare14"), ("ce14", rare/"ce14"),
                          ("ce10", base/"replay-dg"), ("dense10", base/"replay-dense")):
            run = read(src/"run.json")
            for key in ("split_sha256", "class_order", "encoder_cache", "optimizer", "stages",
                        "device", "torch_version", "trainable_parameters", "replay_budget_bytes"):
                assert run[key] == reference[key], (src, key)
            cfg = run["arguments"]
            allowed = {"command", "cache", "output", "epochs", "dg", "rare_activation_start_epoch",
                       "rare_activation_threshold", "rare_activation_weight"}
            for key in (cfg.keys() | reference["arguments"].keys()) - allowed:
                assert cfg.get(key) == reference["arguments"].get(key), (src, key)
            assert cfg["epochs"] == (14 if name.endswith("14") else 10)
            assert cfg["dg"] == (name != "dense10") and cfg["replay"]
            assert ("rare_activation_start_epoch" in cfg) == (name == "rare14")
            if name == "rare14":
                assert (cfg["rare_activation_start_epoch"], cfg["rare_activation_threshold"],
                        cfg["rare_activation_weight"]) == (8, .2, .15)
            trial(src, args.output/folder/name, cache, seed, args.cutoff)


if __name__ == "__main__":
    main()
