"""Validate matched joint runs, re-score checkpoints and report capacity effects."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_capacity import SEEDS, WIDTHS, hidden, params
from run_cls import BATCH, METRICS, FeatureCache, head, prepare, read, reference, write
from run_correction import BirdClassifier
from summarize_baselines import means
from summarize_correction import on_pairs

KINDS = ("mlp", "dense", "dg")
CONTRASTS = (("dg", "dense"), ("dg", "mlp"), ("dense", "mlp"), ("dg", "linear"),
             ("dense", "linear"), ("mlp", "linear"))


def load(path, meta, kind, w):
    cfg = read(path / "run.json")
    state = torch.load(path / "model.pt", weights_only=True, map_location="cpu")
    if kind in ("linear", "mlp"):
        if (any(cfg[k] != v for k, v in meta.items()) or cfg["head"] != kind
                or cfg["steps"] != 1500 or cfg["draws"] != 47940):
            raise ValueError(f"CLS protocol mismatch at {path}")
        model = head(kind, 768, 200, hidden(w))
        model.load_state_dict(state)
        scores = read(path / "metrics.json")["scores"]
    else:
        dg = kind == "dg"
        scores = reference(path, meta, dg)
        if (cfg["model_args"] != dict(num_classes=200, feature_dim=768, local_queries=4,
                                      descriptor_dim=128, dg_width=w, active_fraction=.1, dg=dg)
                or cfg["active_units"] != (round(w * .1) if dg else w)
                or any(state[k] != cfg[k] for k in ("model_args", "class_order", "encoder_cache"))
                or cfg["trainable_parameters"] != params(w)
                or scores["steps"] != 1500 or scores["draws"] != 47940):
            raise ValueError(f"Local protocol mismatch at {path}")
        model = BirdClassifier(**cfg["model_args"])
        model.load_state_dict(state["model_state_dict"])
    if sum(p.numel() for p in model.parameters()) != cfg["trainable_parameters"]:
        raise ValueError(f"Parameter mismatch at {path}")
    return model.eval(), {k: scores[k] for k in METRICS}


@torch.inference_mode()
def verify(cache, evaluation, models, expected):
    """Compute all pair metrics from full test scores and cosine matrices."""
    x, labels, columns, pairs = evaluation
    rows = np.flatnonzero(~cache.is_train)
    codes = {name: [] for name in models}
    for i in range(0, len(rows), BATCH):
        tokens = cache.read(rows[i:i+BATCH]).float()
        for name, model in models.items():
            z = model.encode(tokens) if isinstance(model, BirdClassifier) else model[:-1](x[i:i+BATCH])
            codes[name].append(z.contiguous())
    for name, model in models.items():
        classifier = model.classify if isinstance(model, BirdClassifier) else model[-1]
        logits = torch.cat([classifier(z) for z in codes[name]]).numpy()
        stats = means(list(on_pairs(logits, columns, labels, pairs).values()))
        z = F.normalize(torch.cat(codes[name])).double().numpy()
        groups = {c: z[labels == c] for c in np.unique(pairs)}
        within = []
        for g in groups.values():
            sim = g @ g.T
            within.append(sim[~np.eye(len(g), dtype=bool)].mean())
        between = [(groups[a] @ groups[b].T).mean() for a, b in pairs]
        check = dict(top1=(logits.argmax(1) == columns[labels]).mean(), binary=stats["binary_error"],
                     confusion=stats["confusion"], auc=stats["auc"], gap=np.mean(within) - np.mean(between))
        for k in METRICS:
            np.testing.assert_allclose(check[k], expected[name][k], rtol=0,
                                       atol=1e-6 if k == "gap" else 1e-12, err_msg=f"{name} {k}")


def delta(a, b):
    return {k: a[k] - b[k] for k in METRICS}


def summarize(records):
    result = {}
    for w in WIDTHS:
        rows = {s: records[s][w] for s in SEEDS}
        avg = {kind: means([r[kind] for r in rows.values()]) for kind in (*KINDS, "linear")}
        contrasts = {}
        for a, b in CONTRASTS:
            paired = {s: delta(r[a], r[b]) for s, r in rows.items()}
            contrasts[f"{a} - {b}"] = dict(by_seed=paired, mean=means(list(paired.values())))
        changes = {}
        for kind in KINDS:
            paired = {s: delta(r[kind], records[s][2048][kind]) for s, r in rows.items()}
            changes[kind] = dict(by_seed=paired, mean=means(list(paired.values())))
        result[w] = dict(active=round(.1*w), mlp_hidden=hidden(w), local_params=params(w),
                         mlp_params=969*hidden(w)+200, means=avg, contrasts=contrasts, vs_2048=changes)
    return result


def collect(args):
    cache = FeatureCache(args.cache)
    records = {}
    for s in SEEDS:
        meta, _, _, _, evaluation = prepare(cache, s)
        folder = f"seed-{s}"
        linear, fixed = load(args.cls / folder / "linear", meta, "linear", 2048)
        models, expected = {"linear": linear}, {"linear": fixed}
        records[s] = {}
        for w in WIDTHS:
            row = records[s][w] = {"linear": fixed}
            for kind in KINDS:
                path = args.output / folder / str(w) / kind
                if w == 2048:
                    path = args.cls / folder / kind if kind == "mlp" else args.baseline / folder / f"joint-{kind}"
                key = f"{w}/{kind}"
                models[key], row[kind] = load(path, meta, kind, w)
                expected[key] = row[kind]
        verify(cache, evaluation, models, expected)
        print(f"Seed {s}: verified {len(models)} checkpoints", flush=True)
    data = dict(records=records, widths=summarize(records), linear_params=153800,
                baseline=str(args.baseline), cls=str(args.cls), cache=str(args.cache),
                steps=1500, draws=47940, verified_checkpoints=len(SEEDS)*(1+len(KINDS)*len(WIDTHS)))
    write(args.output / "summary.json", data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--cls", type=Path, default=Path("runs/cls-20261211"))
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args())
