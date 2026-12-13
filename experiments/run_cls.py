"""Joint linear and parameter-matched MLP probes on frozen CLS alone."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from run_correction import FeatureCache, make_protocol, read, run, small_cache
from scn_cp.metrics import _hard_pairs
from summarize_baselines import extract, means
from summarize_correction import on_pairs

HEADS = ("linear", "mlp")
REFERENCES = ("joint-dense", "joint-dg")
METRICS = ("top1", "binary", "confusion", "auc", "gap")
BATCH = 32
# h*(768 + 1 + 200) + 200 is closest to the dense head's parameter count.
WIDTH = round((1_822_592 - 200) / 969)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(array):
    return hashlib.sha256(array.astype("<i8").tobytes()).hexdigest()


def head(kind, dim, classes, width=WIDTH):
    if kind == "linear":
        return nn.Sequential(nn.Linear(dim, classes))
    if kind == "mlp":
        return nn.Sequential(nn.Linear(dim, width), nn.ReLU(), nn.Linear(width, classes))
    raise ValueError(kind)


def cls_rows(cache, rows):
    return torch.cat([cache.read(rows[i:i+BATCH])[:, 0].float() for i in range(0, len(rows), BATCH)])


@torch.no_grad()
def evaluate(model, x, labels, columns, pairs):
    hidden = torch.cat([model[:-1](b) for b in x.split(BATCH)])
    logits = torch.cat([model[-1](b) for b in hidden.split(BATCH)]).numpy()
    rows = on_pairs(logits, columns, labels, pairs)
    stats = means(list(rows.values()))
    # Cosine diagnostics only. Classification uses unnormalized inputs and affine logits.
    z = F.normalize(hidden).double().numpy()
    groups = {c: z[labels == c] for c in np.unique(pairs)}
    within = []
    for g in groups.values():
        sim = g @ g.T
        within.append((sim.sum() - sim.trace()) / (len(g) * (len(g) - 1)))
    for (a, b), row in rows.items():
        row.update(class_ids=[a, b], between=float((groups[a] @ groups[b].T).mean()))
    gap = np.mean(within) - np.mean([r["between"] for r in rows.values()])
    scores = dict(top1=float((logits.argmax(1) == columns[labels]).mean()), binary=stats["binary_error"],
                  confusion=stats["confusion"], auc=stats["auc"], gap=float(gap))
    return dict(scores=scores, pairs=list(rows.values()))


def fit(dest, kind, meta, orders, x, y, evaluation, width=WIDTH):
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(meta["seed"])
    model = head(kind, x.shape[1], len(meta["class_order"]), width)
    opt = torch.optim.AdamW(model.parameters(), lr=meta["lr"], weight_decay=meta["weight_decay"])
    losses = []
    for order in orders:
        total = 0.
        for i in range(0, len(order), BATCH):
            idx = order[i:i+BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(order))
    steps = int(opt.state[next(model.parameters())]["step"])
    config = dict(meta, head=kind, architecture=str(model), trainable_parameters=sum(p.numel() for p in model.parameters()),
                  steps=steps, draws=int(orders.size))
    write(dest / "run.json", config)
    torch.save(model.state_dict(), dest / "model.pt")
    result = evaluate(model.eval(), *evaluation)
    restored = head(kind, x.shape[1], len(meta["class_order"]), width)
    restored.load_state_dict(torch.load(dest / "model.pt", weights_only=True))
    if evaluate(restored.eval(), *evaluation) != result:
        raise RuntimeError(f"Checkpoint mismatch at {dest}")
    write(dest / "metrics.json", dict(result, train_loss=losses))
    print(dest, steps, result["scores"], flush=True)
    return dict(result["scores"], parameters=config["trainable_parameters"], steps=steps, draws=int(orders.size))


def reference(path, meta, dg):
    cfg, m = read(path / "run.json"), read(path / "metrics.json")
    expected = dict(seed=meta["seed"], base_classes=200, dg=dg, replay=False, adaptive_sampling=False,
                    adaptive_stopping=False, validation_fraction=.2, batch_size=BATCH, epochs=10, lr=.0003,
                    evaluate_on="test", separation_weight=0, correction="off", discrimination="off",
                    spike_steps=0, pair_refinement=None)
    if (any(cfg[k] != meta[k] for k in ("class_order", "split_sha256", "encoder_cache", "torch_version", "device"))
            or any(cfg["arguments"].get(k) != v for k, v in expected.items())
            or cfg["optimizer"]["name"] != meta["optimizer"] or cfg["optimizer"]["weight_decay"] != meta["weight_decay"]
            or m["evaluation_split"] != "test" or len(m["stages"]) != 1
            or [p["class_ids"] for p in m["separation"]["pairs"]] != meta["pairs"]):
        raise ValueError(f"Incompatible reference at {path}")
    r = extract(cfg, m)
    return dict({k: r[k] for k in METRICS}, parameters=r["parameters"], steps=r["steps"], draws=r["new_draws"])


def prepare(cache, seed, smoke=False):
    classes = len(cache.class_names)
    p = make_protocol(cache.labels, cache.is_train, classes, 10, .2, seed)
    splits = dict(train=p.train_indices, validation=p.validation_indices, test=p.test_indices)
    split = "validation" if smoke else "test"
    left, right, _ = _hard_pairs(cache, p.validation_indices, BATCH, 4 if smoke else 25)
    pairs = list(zip(left.tolist(), right.tolist()))
    epochs = 2 if smoke else 10
    rng = np.random.default_rng([seed, 1])
    orders = np.stack([rng.permutation(len(p.train_indices)) for _ in range(epochs)])
    meta = dict(seed=seed, device="cpu", torch_version=str(torch.__version__), encoder_cache=cache.metadata,
                class_order=p.class_order.tolist(), validation_fraction=.2, evaluation_split=split,
                split_sha256={k: digest(np.column_stack((cache.image_ids[v], cache.labels[v]))) for k,v in splits.items()},
                split_sizes={k: len(v) for k,v in splits.items()}, pairs=[list(pair) for pair in pairs],
                order_sha256=digest(p.train_indices[orders]), optimizer="AdamW", lr=.0003, weight_decay=.01,
                loss="cross_entropy", batch_size=BATCH, epochs=epochs, replay=False, dg=False)
    x = cls_rows(cache, p.train_indices)
    y = torch.from_numpy(p.class_to_column[cache.labels[p.train_indices]])
    evaluation = (cls_rows(cache, splits[split]), cache.labels[splits[split]], p.class_to_column, pairs)
    return meta, orders, x, y, evaluation


def study(cache, output, baseline, seed, smoke=False):
    meta, orders, x, y, evaluation = prepare(cache, seed, smoke)
    scores = {}
    if not smoke:
        for name in REFERENCES:
            scores[name] = reference(baseline / f"seed-{seed}" / name, meta, name == "joint-dg")
    for kind in HEADS:
        scores[kind] = fit(output / f"seed-{seed}" / kind, kind, meta, orders, x, y, evaluation)
    if len({(s["steps"], s["draws"]) for s in scores.values()}) != 1:
        raise ValueError("Unmatched training budgets")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    if len(cache.class_names) != 200 or cache.feature_dim != 768:
        parser.error("Expected 200 CUB classes and 768-dimensional features")
    smoke = args.output / "smoke"
    smoke.mkdir(parents=True, exist_ok=False)
    mini = smoke / "small-cache"
    small_cache(mini, args.cache)
    for replay in (True, False):
        for kind in ("dense-ce", "dg-ce"):
            run(mini, smoke / ("replay" if replay else "no-replay") / kind, "cpu", 42, kind, small=True, replay=replay)
    study(FeatureCache(mini), smoke, None, 42, smoke=True)
    if args.smoke_only:
        return
    records = {str(s): study(cache, args.output, args.baseline, s) for s in (42, 73)}
    write(args.output / "records.json", dict(baseline=str(args.baseline), records=records))


if __name__ == "__main__":
    main()
