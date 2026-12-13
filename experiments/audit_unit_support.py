"""Relate training-set winner frequencies to held-out A/B logit contributions.

Uses frozen baseline checkpoints. The final replay bank defines the same five
reference images per class for both protocols. No test image is evaluated.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from refit_heads import BirdClassifier, FeatureCache, make_pool, read, write
from scn_cp.metrics import _hard_pairs
from summarize_baselines import means
from summarize_correction import on_pairs


GROUPS = ("both", "one", "few", "absent")
MODES = ("joint", "replay")


def auc(d, positive):
    gap = d[positive, None] - d[~positive]
    return float((gap > 0).mean() + .5 * (gap == 0).mean())


def layers(model, size, reader):
    blocks = []
    for start in range(0, size, 32):
        tokens = reader(np.arange(start, min(start + 32, size)))
        fused = model.descriptors(tokens)
        response = F.softplus(model.dg_projection(fused))
        code = model.compete(response)
        if not start:
            torch.testing.assert_close(code, model.encode(tokens))
        block = dict(cls=tokens[:, 0].float(), fused=fused, response=response, code=code)
        if model.active_units < response.shape[1]:
            block["mask"] = (code > 0).float()
        blocks.append(block)
    return {key: torch.cat([block[key] for block in blocks]) for key in blocks[0]}


def probe(reference, validation, protocol, labels, pairs):
    results = {}
    cols = protocol.class_to_column
    for key, rows in reference.items():
        centers = F.normalize(rows, dim=1).reshape(200, 5, -1).mean(1)
        directions = F.normalize(centers, dim=1)[protocol.class_order]
        scores = (F.normalize(validation[key], dim=1) @ directions.T).numpy()
        results[key] = means(list(on_pairs(scores, cols, labels, pairs).values()))
        results[key]["top1"] = float((scores.argmax(1) == cols[labels]).mean())
    return results


def decompose(z, weights, counts, labels, pairs, scores, cols, threshold):
    """Keep the original L2 denominator. Group by training support, never by val label."""
    records = []
    for a, b in pairs:
        rows = np.flatnonzero((labels == a) | (labels == b))
        positive = labels[rows] == a
        assert positive.sum() == (~positive).sum() == 6
        i, j = cols[[a, b]]
        terms = z[rows] * (weights[i] - weights[j])
        d = terms.sum(1)
        np.testing.assert_allclose(d, scores[rows, i] - scores[rows, j], atol=1e-5)
        lo, hi = np.minimum(counts[a], counts[b]), np.maximum(counts[a], counts[b])
        masks = np.stack([lo >= threshold, (lo < threshold) & (hi >= threshold),
                          (hi > 0) & (hi < threshold), hi == 0])
        assert np.all(masks.sum(0) == 1)
        components = terms @ masks.T
        np.testing.assert_allclose(components.sum(1), d, atol=1e-10)
        slots = (z[rows] > 0).astype(int) @ masks.T
        assert np.all(slots.sum(1) == 205)
        aligned = np.where(positive[:, None], components, -components)
        result = {}
        for g, name in enumerate(GROUPS):
            result[name] = dict(slots=float(slots[:, g].mean()),
                                margin=float(aligned[:, g].mean()),
                                auc_drop=auc(d, positive) - auc(d - components[:, g], positive))
        records.append(dict(pair=[a, b], groups=result))
    return dict(groups={g: means([r["groups"][g] for r in records]) for g in GROUPS},
                pairs=records)


@torch.inference_mode()
def audit(cache, folder, seed):
    ref = read(folder / "replay-dg/run.json")
    p, bank = make_pool(cache, ref)
    val, cols = p.validation_indices, p.class_to_column
    assert len(bank) == 1000 and np.array_equal(bank.labels, np.arange(200).repeat(5))
    assert len(val) == 1200 and cache.is_train[val].all()
    assert not np.intersect1d(p.train_indices, val).size
    assert ref["stages"] == [s.tolist() for s in p.stages]
    for key, rows in (("train", p.train_indices), ("validation", val)):
        ids = np.column_stack((cache.image_ids[rows], cache.labels[rows])).astype("<i8")
        assert hashlib.sha256(ids.tobytes()).hexdigest() == ref["split_sha256"][key]
    a, b, _ = _hard_pairs(cache, val, 32, 25)
    pairs = list(zip(a.tolist(), b.tolist()))
    labels = cache.labels[val]
    out = {}
    for mode in MODES:
        for arch in ("dg", "dense"):
            name = f"{mode}-{arch}"
            source = folder / name
            cfg = read(source / "run.json")
            ck = torch.load(source / "model.pt", weights_only=True, map_location="cpu")
            assert cfg["arguments"]["seed"] == seed and cfg["split_sha256"] == ref["split_sha256"]
            assert cfg["arguments"]["replay"] == (mode == "replay")
            assert cfg["encoder_cache"] == ck["encoder_cache"] == cache.metadata
            assert cfg["class_order"] == ck["class_order"] == p.class_order.tolist()
            assert ck["model_args"] == cfg["model_args"]
            model = BirdClassifier(**ck["model_args"]).eval()
            model.load_state_dict(ck["model_state_dict"])
            assert model.active_units == (205 if arch == "dg" else 2048)
            reference = layers(model, len(bank), lambda idx: bank.read(idx)[0])
            validation = layers(model, len(val), lambda idx: cache.read(val[idx]))
            z = validation["code"]
            scores = model.classify(z).numpy()
            pair_scores = on_pairs(scores, cols, labels, pairs)
            summary = means(list(pair_scores.values()))
            summary["top1"] = float((scores.argmax(1) == cols[labels]).mean())
            old = [s for (a, b), s in pair_scores.items() if max(cols[a], cols[b]) < 190]
            probes = probe(reference, validation, p, labels, pairs)
            out[name] = dict(scores=summary, old_old=means(old), n_old_old=len(old), probes=probes)
            assert probes["cls"] == out["joint-dg"]["probes"]["cls"]
            if arch == "dg":
                counts = reference["mask"].reshape(200, 5, -1).sum(1).numpy()
                weights = F.normalize(model.class_weights, dim=1) * model.logit_scale
                for threshold in (3, 2, 4):
                    result = decompose(z.double().numpy(), weights.double().numpy(), counts,
                                       labels, pairs, scores, cols, threshold)
                    out[name][str(threshold)] = result
            else:
                assert probes["response"] == probes["code"]
            print(seed, name, summary, flush=True)
    return dict(models=out, reference_bytes=bank.used_bytes, validation_sha256=ref["split_sha256"]["validation"],
                encoder_sha256=cache.metadata["weights_sha256"], torch_version=str(torch.__version__),
                class_pairs=[[cache.class_names[a], cache.class_names[b]] for a, b in pairs])


def summarize(records):
    by_seed, changes, probe_changes = {}, {}, {}
    for seed, data in records.items():
        models = data["models"]
        by_seed[seed] = {}
        changes[seed] = {}
        probe_changes[seed] = {}
        for mode in MODES:
            dg, dense = models[mode+"-dg"], models[mode+"-dense"]
            by_seed[seed][mode] = dg["3"]["groups"]
            changes[seed][mode] = {k: dg["scores"][k] - dense["scores"][k] for k in dg["scores"]}
            dp, bp = dg["probes"], dense["probes"]
            probe_changes[seed][mode] = {
                layer: {k: dp[layer][k] - bp[layer][k] for k in dp[layer]}
                for layer in ("fused", "response", "code")}
            probe_changes[seed][mode]["dg_code_minus_response"] = {
                k: dp["code"][k] - dp["response"][k] for k in dp["code"]}
        changes[seed]["replay_minus_joint"] = {
            g: {k: by_seed[seed]["replay"][g][k] - by_seed[seed]["joint"][g][k]
                for k in by_seed[seed]["joint"][g]} for g in GROUPS}
    avg = {mode: {g: means([r[mode][g] for r in by_seed.values()]) for g in GROUPS} for mode in MODES}
    probes = {name: {key: means([r["models"][name]["probes"][key] for r in records.values()])
                     for key in model["probes"]}
              for name, model in next(iter(records.values()))["models"].items()}
    return dict(split="validation", threshold=3, averages=avg, by_seed=by_seed, probes=probes,
                paired_deltas=changes, probe_deltas=probe_changes, details=records)


def plot(report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from plot_baselines import DENSE, DG, FONT, GRID, INK, MUTED, axes, label

    fig = Figure(figsize=(13.5, 5.6), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .04, .926, "易混鸟种的判别证据来自哪些单元？", 20)
    label(fig, .04, .842, "CUB-200-2011    /    有回放的增量学习    /    每种 5 张训练参考图、6 张验证图    /    每个种子 25 对，种子 42、73 等权", 11, MUTED)
    label(fig, .04, .735, "205 个入选单元与正确类平均分差", 14)
    label(fig, .04, .661, "■  入选数量占比", 11, "#627F98")
    label(fig, .20, .661, "■  分差贡献占比", 11, "#624899")
    groups = report["averages"]["replay"]
    left = axes(fig, [.139, .222, .326, .39], "x")
    for key, color, off in (("slots", "#627F98", .155), ("margin", "#624899", -.155)):
        values = np.array([groups[g][key] for g in ("one", "both", "few", "absent")])
        bars = left.barh(np.arange(3, -1, -1) + off, 100*values/values.sum(), height=.26, color=color)
        left.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9.5, color=INK)
    left.set_yticks(range(3, -1, -1), ["仅一方常见", "双方都常见", "双方都低频*", "参考图中未见"],
                    fontproperties=FONT, fontsize=10.5)
    left.set(xlim=(0, 81), xticks=[0, 20, 40, 60, 80])
    label(fig, .534, .735, "各层采用相同原型读出时的二选一错误率", 14)
    label(fig, .534, .661, "●  同宽稠密", 11, DENSE)
    label(fig, .66, .661, "●  DG", 11, DG)
    right = axes(fig, [.645, .222, .304, .39], "x")
    for y, layer in enumerate(("code", "response", "fused")):
        x = [100*report["probes"]["replay-"+name][layer]["binary_error"] for name in ("dense", "dg")]
        right.plot(x, [y, y], color=GRID, lw=4, zorder=1)
        for value, color in zip(x, (DENSE, DG)):
            right.scatter(value, y, s=68, color=color, zorder=2)
            right.annotate(f"{value:.2f}%", (value, y), (0, 10), textcoords="offset points",
                           ha="center", color=color, fontsize=10)
    right.set_yticks([2, 1, 0], ["融合后", "投影与激活后", "最终编码"], fontproperties=FONT, fontsize=10.5)
    right.set(xlim=(19, 27), ylim=(-.38, 2.65), xticks=[19, 21, 23, 25, 27])
    label(fig, .04, .106, "常见指在该物种至少 3 张参考图中入选。* 双方均未达 3 张，至少出现 1 次。分差按正确类减竞争类计算。", 10, MUTED)
    label(fig, .04, .052, "各层分别用同一批训练图建立余弦原型。稠密组保留所有单元。验证图也用于选取易混种对，结果仅供探索。", 10, MUTED)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/baselines-20261211"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = FeatureCache(args.cache)
    records = {str(seed): audit(cache, args.baseline / f"seed-{seed}", seed) for seed in (42, 73)}
    report = summarize(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "summary.json", report)
    plot(report, args.output / "comparison.png")


if __name__ == "__main__":
    main()
