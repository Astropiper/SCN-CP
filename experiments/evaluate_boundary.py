"""Reload all stage checkpoints and evaluate held-out folds without fitting on them."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_boundary import (BUDGET, CONFIRM, DEVELOP, K, MAIN, PROBES, BirdClassifier, FeatureCache,
                          ReplayBuffer, TrainingRows, digest, fingerprint, split_hashes, write)
from scn_cp.boundary import additional_indices
from scn_cp.metrics import _hard_pairs
from scn_cp.train import _forgetting
from summarize_correction import on_pairs


def read(path):
    return json.loads(path.read_text())


def folds(cache, p, seed, pair_feature="cls"):
    val = p.validation_indices
    if seed in DEVELOP:
        halves = []
        for c in range(len(p.class_order)):
            ix = val[cache.labels[val] == c]
            assert len(ix) == 6
            halves.append(np.random.default_rng([seed, 205, c]).permutation(ix[np.argsort(cache.image_ids[ix])]))
        a, b = [np.sort(x.flatten()) for x in np.split(np.stack(halves), 2, axis=1)]
        assert np.array_equal(np.sort(np.r_[a, b]), val)
        splits = [(a, b), (b, a)]
    else:
        splits = [(val, p.test_indices)]
    plan = []
    for selection, scored in splits:
        assert not np.intersect1d(selection, scored).size
        a, b, _ = _hard_pairs(cache, selection, 32, 25, pair_feature)
        plan.append(dict(selection=selection.tolist(), scored=scored.tolist(),
                         pairs=[list(x) for x in zip(a.tolist(), b.tolist())]))
    return plan


def by_class(scores, cols, old):
    pred = scores.argmax(1)
    correct = pred == cols
    n = np.bincount(cols, minlength=scores.shape[1])
    assert n.min() > 0
    return dict(top1=float(correct.mean()), old=float(correct[cols < old].mean()) if old else None,
                new=float(correct[cols >= old].mean()), first_new_column=old,
                class_accuracy=(np.bincount(cols, weights=correct)/n).tolist(),
                predicted_new=float((pred >= old).mean()), predictions=digest(pred))


def average(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def pair_stats(scores, columns, labels, pairs):
    base = on_pairs(scores, columns, labels, pairs)
    for a, b in pairs:
        d = scores[:, columns[a]] - scores[:, columns[b]]
        pick_a = (d > 0) | ((d == 0) & (columns[a] < columns[b]))
        x, y = labels == a, labels == b
        row = base[a, b]
        row.update(a_to_b=float((~pick_a[x]).mean()), b_to_a=float(pick_a[y].mean()),
                   margin=float(np.r_[d[x], -d[y]].mean()),
                   other=1-row["hard_top1"]-row["confusion"])
    return base


def layers(model, rows, reader):
    blocks = []
    for i in range(0, len(rows), 32):
        x = model.descriptors(reader(rows[i:i+32]))
        r = F.softplus(model.dg_projection(x))
        z = model.compete(r)
        assert torch.all((z > 0).sum(1) == model.active_units)
        blocks.append((x, r, z))
    return dict(zip(("fused", "response", "code"), (torch.cat(t) for t in zip(*blocks))))


def prototype_scores(ref, data, ref_cols):
    # Every reference class contributes the same five training rows.
    result = {}
    for key, x in ref.items():
        centers = F.normalize(x, dim=1)[np.argsort(ref_cols)].reshape(-1, 5, x.size(1)).mean(1)
        result[key] = (F.normalize(data[key], dim=1) @ F.normalize(centers, dim=1).T).numpy()
    return result


def masks(r, seed):
    winners = r.topk(K, sorted=False).indices
    rng = torch.Generator().manual_seed(seed + 72051)
    return dict(winner=winners, near=additional_indices(r, winners, "near"),
                random=additional_indices(r, winners, "random", rng))


def geometry(z, support, labels, pairs):
    ids = sorted({c for pair in pairs for c in pair})
    cos, overlap = {}, {}
    for c in ids:
        idx = np.flatnonzero(labels == c)
        for data, dest in ((z, cos), (support, overlap)):
            x = data[idx]
            mat = x @ x.T
            dest[c] = float(mat[~torch.eye(len(idx), dtype=torch.bool)].mean())
    return cos, overlap


def evaluate_folds(plan, rows, cache, p, old, scores, data, refs, ref_labels, seed):
    labels = cache.labels[rows]
    columns = p.class_to_column
    seen = scores.shape[1]
    probe = prototype_scores(refs, data, columns[ref_labels])
    rank = masks(data["response"], seed)
    support = torch.zeros_like(data["response"]).scatter_(1, rank["winner"], 1.)
    freq = torch.zeros_like(refs["response"]).scatter_(1, refs["response"].topk(K).indices, 1.)
    freq = freq.reshape(-1, 5, 2048).mean(1)
    by_species = dict(zip(ref_labels[::5].tolist(), freq))
    records = []
    for fold in plan:
        pairs = [(a, b) for a, b in fold["pairs"] if max(columns[a], columns[b]) < seen]
        take = np.isin(rows, fold["scored"])
        y = labels[take]
        stats = pair_stats(scores[take], columns, y, pairs)
        probes = {key: on_pairs(s[take], columns, y, pairs) for key, s in probe.items()}
        within, overlap = geometry(data["code"][take], support[take]/K**.5, y, pairs)
        details = []
        for a, b in pairs:
            i, j = [np.flatnonzero(take & (labels == c)) for c in (a,b)]
            drift = by_species[a] - by_species[b]
            diff = {key:float((drift[ix[i]].mean()-drift[ix[j]].mean())/2) for key, ix in rank.items()}
            between = float((data["code"][i] @ data["code"][j].T).mean())
            cross = float((support[i] @ support[j].T).mean()/K)
            kind = "old_old" if max(columns[a], columns[b]) < old else (
                   "new_new" if min(columns[a], columns[b]) >= old else "old_new")
            details.append(dict(pair=[a,b], kind=kind, original=stats[a,b],
                                probes={k:v[a,b] for k,v in probes.items()}, support_diff=diff,
                                between_cosine=between, between_overlap=cross))
        summary = average(list(stats.values()))
        if details:
            summary.update(gap=float(np.mean(list(within.values()))-np.mean([d["between_cosine"] for d in details])),
                           within_overlap=float(np.mean(list(overlap.values()))),
                           between_overlap=float(np.mean([d["between_overlap"] for d in details])))
        records.append(dict(scores=summary, details=details,
                            support_diff=average([d["support_diff"] for d in details]),
                            probes={k:average(list(v.values())) for k,v in probes.items()}))
    return records, support.bool()


def flat_results(model, z, rows, cache, plan, p, seen, old, history):
    scores = torch.cat([model.classify(x)[:, :seen] for x in z.split(32)]).numpy()
    labels = cache.labels[rows]
    results = by_class(scores, p.class_to_column[labels], old)
    results["forgetting"] = _forgetting(history+[results])
    return results, scores


def validate_training(folder, seed, groups):
    reference = None
    for name in groups:
        record = read(folder/name/"training.json")
        head = record["head"]
        assert head["steps"] == 640 and head["draws"] == 20000
        assert record["trainable"] == (1722368 if name.endswith("-fixed") else 1822592)
        assert record["seed"] == seed and record["group"] == name
        stages = record["stages"]
        assert [s["steps"] for s in stages] == [750]+[80]*10
        assert sum(s["draws"] for s in stages) == 47940
        check = (head["initial_sha256"], head["order"],
                 [(s["order"], s["bank_sha256"], s["steps"], s["replay_draws"], s["draws"]) for s in stages])
        assert reference is None or reference == check
        reference = check
    return reference[2]


@torch.no_grad()
def evaluate(cache, root, seed):
    folder = root/f"seed-{seed}"
    run = read(folder/"run.json")
    view = TrainingRows(cache, seed, False)
    p = view.protocol
    assert run["split_sha256"] == split_hashes(view) and run["class_order"] == p.class_order.tolist()
    assert run["encoder_cache"] == cache.metadata and run["torch_version"] == str(torch.__version__)
    groups = MAIN + PROBES if seed in DEVELOP else MAIN
    expected = validate_training(folder, seed, groups)
    plan = folds(cache, p, seed, run.get("pair_feature", "cls"))
    write(folder/"folds.json", plan)
    evaluation = p.validation_indices if seed in DEVELOP else p.test_indices
    if seed in DEVELOP:
        assert cache.is_train[evaluation].all()
    bank = ReplayBuffer((257, 768), BUDGET, seed)
    model = BirdClassifier(200, descriptor_source=run["model"]["descriptor_source"]).eval()
    history = {g:[] for g in groups}
    previous = {}
    switch = None
    old = 0
    for t, classes in enumerate(p.stages, 1):
        seen = old+len(classes)
        bank.update(view, view.stage(classes))
        assert fingerprint(bank) == expected[t-1][1] and bank.used_bytes == 394760000
        ref = np.concatenate([np.flatnonzero(bank.labels == c)[:5] for c in np.unique(bank.labels)])
        assert len(ref) == 5*seen
        rows = evaluation[p.class_to_column[cache.labels[evaluation]] < seen]
        for name in (("dg","dense") if t == 1 else groups):
            if t == 1:
                state = torch.load(folder/f"base-{name}.pt", weights_only=True)["model"]
            else:
                state = torch.load(folder/name/f"stage-{t:02}.pt", weights_only=True)
            model.load_state_dict(state)
            model.active_units = 2048 if name.startswith(("dense", "switch")) else K
            data = layers(model, rows, cache.read)
            refs = layers(model, ref, lambda ix:bank.read(ix)[0])
            original, scores = flat_results(model, data["code"], rows, cache, plan, p, seen, old, history[name])
            reports, mask = evaluate_folds(plan, rows, cache, p, old, scores, data, refs, bank.labels[ref], seed)
            if t > 1:
                same = p.class_to_column[cache.labels[rows]] < old
                original["retention"] = float((mask[same] & previous[name]).sum(1).float().mean()/K)
            previous[name] = mask
            original.update(stage=t, folds=reports, seen=seen)
            history[name].append(original)
            if t == 1 and name == "dg" and seed in DEVELOP:
                switched, _ = flat_results(model, F.normalize(data["response"], dim=1), rows, cache,
                                           plan, p, seen, old, [])
                switch = dict(dg=original["top1"], dense=switched["top1"])
            if seen == 200:
                fresh = torch.load(folder/name/"fresh.pt", weights_only=True)
                assert all(torch.equal(v,fresh[k]) for k,v in state.items() if k != "class_weights")
                model.load_state_dict(fresh)
                after, logits = flat_results(model, data["code"], rows, cache, plan, p, seen, old, history[name][:-1])
                after["folds"] = []
                for f, block in zip(plan,reports):
                    take = np.isin(rows, f["scored"])
                    stats = pair_stats(logits[take], p.class_to_column, cache.labels[rows[take]],
                                       [tuple(d["pair"]) for d in block["details"]])
                    after["folds"].append(dict(scores=average(list(stats.values())),
                                             details=[dict(pair=d["pair"],kind=d["kind"],fresh=stats[tuple(d["pair"])])
                                                      for d in block["details"]]))
                write(folder/name/"evaluation.json", dict(stages=history[name], fresh=after,
                      immediate_switch=switch if name.startswith("switch") else None))
        if t == 1:
            for name in set(groups)-{"dg","dense"}:
                history[name] = history["dg"].copy()
                previous[name] = previous["dg"]
        old = seen
        print(seed, t, "classes", seen, "DG/near Top-1",
              *(f"{history[g][-1]['top1']:.2%}" for g in ("dg","near")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seed", type=int, choices=DEVELOP+CONFIRM, required=True)
    opts = parser.parse_args()
    evaluate(FeatureCache(opts.cache), opts.folder, opts.seed)
