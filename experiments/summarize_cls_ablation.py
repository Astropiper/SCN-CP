"""Verify paired CUB runs and measure what the fitted model uses at inference."""

import hashlib
import json

import numpy as np
import torch

from plot_baselines import FONT, INK, MUTED, Figure, FigureCanvasAgg, axes, label
from run_cls_ablation import SEEDS, arguments, location
from scn_cp.features import FeatureCache
from scn_cp.model import DESCRIPTOR_SOURCES, BirdClassifier
from scn_cp.protocol import make_protocol
from summarize_baselines import GROUPS, difference, extract, means, pairing, read
from summarize_correction import on_pairs


INFERENCE = ("zero", "train-mean", "shuffle")
CONTRASTS = {f"full - {source}": ("full", source) for source in DESCRIPTOR_SOURCES[1:]}
CONTRASTS["cls-only - patch-only"] = ("cls-only", "patch-only")


def load_model(path, run, source=None):
    ckpt = torch.load(path / "model.pt", weights_only=True, map_location="cpu")
    for key in ("encoder_cache", "class_order", "model_args"):
        if ckpt[key] != run[key]:
            raise ValueError(f"Checkpoint {key} disagrees with the run at {path}")
    model_args = dict(ckpt["model_args"])
    if source is not None:
        model_args["descriptor_source"] = source
    model = BirdClassifier(**model_args)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


@torch.inference_mode()
def logits(model, cache, rows, batch_size, replacement=None):
    blocks = []
    for start in range(0, len(rows), batch_size):
        selection = slice(start, start + batch_size)
        tokens = cache.read(rows[selection]).float()
        if replacement is not None:
            tokens[:, 0] = replacement[selection]
        blocks.append(model(tokens).numpy())
    return np.concatenate(blocks)


def cls_rows(cache, rows, batch_size):
    return torch.cat([cache.read(rows[i:i + batch_size])[:, 0].float()
                      for i in range(0, len(rows), batch_size)])


def replacements(cache, protocol, seed, batch_size):
    mean = cls_rows(cache, protocol.train_indices, batch_size).mean(dim=0)
    rows = protocol.test_indices
    order = np.random.default_rng([seed, 5]).permutation(len(rows))
    shuffled = np.empty_like(order)
    shuffled[order] = np.roll(order, 1)
    return {"train-mean": mean.expand(len(rows), -1), "shuffle": cls_rows(cache, rows[shuffled], batch_size)}


def score(values, columns, labels, pairs, first_new):
    pred = values.argmax(axis=1)
    actual = columns[labels]
    correct = pred == actual
    old = actual < first_new
    pair = means(list(on_pairs(values, columns, labels, pairs).values()))
    return dict(top1=float(correct.mean()), binary=pair["binary_error"], confusion=pair["confusion"],
                auc=pair["auc"], old=float(correct[old].mean()) if old.any() else None,
                new=float(correct[~old].mean()) if old.any() else None), correct


def transitions(after, before):
    return dict(gain=int((after & ~before).sum()), loss=int((~after & before).sum()))


def paired(rows):
    return dict(by_seed=rows, mean=means(list(rows.values())))


def collect(args, cache):
    records, evaluations, effects, inference = {}, {}, {}, {}
    for seed in SEEDS:
        records[seed], evaluations[seed], effects[seed], inference[seed] = {}, {}, {}, {}
        shared_splits = None
        replacement = None
        for group in GROUPS:
            reference, budget = None, None
            records[seed][group], correct = {}, {}
            for source in DESCRIPTOR_SOURCES:
                path = location(args, seed, group, source)
                run, metrics = read(path / "run.json"), read(path / "metrics.json")
                cfg = run["arguments"]
                protocol = make_protocol(cache.labels, cache.is_train, cfg["base_classes"], cfg["classes_per_stage"],
                                         cfg["validation_fraction"], seed)
                splits = {name: hashlib.sha256(np.column_stack((cache.image_ids[rows], cache.labels[rows]))
                                                .astype("<i8").tobytes()).hexdigest()
                          for name, rows in (("train", protocol.train_indices), ("validation", protocol.validation_indices),
                                             ("test", protocol.test_indices))}
                if shared_splits is None:
                    shared_splits = splits
                stats = extract(run, metrics)
                key = pairing(run, metrics)
                key["arguments"].pop("descriptor_source", None)
                pairs = key["pairs"]
                schedule = [(stage["training_pool_size"], stage["epochs_trained"], stage["replay_samples_before_stage"],
                             stage["replay_bytes_after_stage"]) for stage in metrics["stages"]]
                if reference is None:
                    reference, budget = key, schedule
                if (key != reference or schedule != budget or run["encoder_cache"] != cache.metadata
                        or run["split_sha256"] != splits or splits != shared_splits
                        or run["class_order"] != protocol.class_order.tolist()
                        or run["torch_version"] != str(torch.__version__) or metrics["evaluation_split"] != "test"
                        or run["model_args"].get("descriptor_source", "full") != source):
                    raise ValueError(f"Paired data, training budget or evaluation mismatch at {path}")

                model = load_model(path, run)
                rows, columns = protocol.test_indices, protocol.class_to_column
                labels, batch_size = cache.labels[rows], cfg["batch_size"]
                first_new = metrics["stages"][-1]["first_new_column"]
                observed, correct[source] = score(logits(model, cache, rows, batch_size), columns, labels,
                                                  pairs, first_new)
                for metric, value in observed.items():
                    if value is None and stats[metric] is None:
                        continue
                    np.testing.assert_allclose(value, stats[metric], atol=1e-12, rtol=0, err_msg=f"{path} {metric}")
                records[seed][group][source] = stats
                print(f"Verified {seed} {group} {source}: {observed['top1']:.2%} Top-1", flush=True)

                if source == "full":
                    evaluations[seed][group] = pairs
                    if replacement is None:
                        replacement = replacements(cache, protocol, seed, batch_size)
                    inference[seed][group] = {}
                    removed = load_model(path, run, "patch-only")
                    for condition in INFERENCE:
                        values = logits(removed if condition == "zero" else model, cache, rows, batch_size,
                                        replacement.get(condition))
                        scores, hits = score(values, columns, labels, pairs, first_new)
                        inference[seed][group][condition] = {
                            "scores": scores, "delta_vs_full": {k: scores[k] - observed[k] for k in scores
                                                                if scores[k] is not None},
                            "correctness_changes": transitions(hits, correct["full"]),
                        }
            group_runs = records[seed][group]
            effects[seed][group] = {name: {**difference(group_runs[a], group_runs[b]),
                                          **transitions(correct[a], correct[b])}
                                    for name, (a, b) in CONTRASTS.items()}

    return {
        "seeds": SEEDS,
        "encoder_cache": str(args.cache.resolve()),
        "full_reference": str(args.baseline.resolve()),
        "test_images": int((~cache.is_train).sum()),
        "hard_pairs_by_seed_and_group": evaluations,
        "runs": records,
        "means": {group: {source: means([records[seed][group][source] for seed in SEEDS])
                          for source in DESCRIPTOR_SOURCES} for group in GROUPS},
        "contrasts": {group: {name: paired({seed: effects[seed][group][name] for seed in SEEDS})
                              for name in CONTRASTS} for group in GROUPS},
        "inference_only": inference,
        "inference_delta_vs_full": {group: {condition: paired({
            seed: inference[seed][group][condition]["delta_vs_full"] for seed in SEEDS})
            for condition in INFERENCE} for group in GROUPS},
    }


def plot(folder, report):
    fig = Figure(figsize=(14.5, 6.2), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .045, .936, "DINOv2 CLS 对 200 类鸟种识别的贡献", 20)
    label(fig, .045, .873, f"CUB 官方测试集 {report['test_images']:,} 张 · 空心点为种子 42、73，实心菱形为均值", 11, MUTED)
    groups = ("联合 · 稠密", "联合 · DG", "回放 · 稠密", "回放 · DG")
    retrain = tuple(zip(list(CONTRASTS)[:3], ("只用 CLS", "只用 patch", "patch 均值代替 CLS")))
    inference = tuple(zip(INFERENCE, ("CLS 描述符置零", "替换为训练 CLS 均值", "跨图打乱 CLS")))
    panels = (("重训后 Top-1 损失", "contrasts", "top1", retrain),
              ("重训后二选一错误率变化", "contrasts", "binary", retrain),
              ("固定模型的 Top-1 损失", "inference_delta_vs_full", "top1", inference))
    colors = ("#00736B", "#AF4B1E", "#5365A6")
    for xi, (title, section, metric, conditions) in enumerate(panels):
        left = (.098, .394, .689)[xi]
        label(fig, left, .800, title + "（百分点）", 12)
        ax = axes(fig, [left, .25, .259, .507], "x")
        ax.axvline(0, color=INK, lw=.9)
        ax.set_ylim(-.55, 3.55)
        ax.set_yticks([3, 2, 1, 0], groups if xi == 0 else [], fontproperties=FONT)
        for gi, group in enumerate(GROUPS):
            for ci, (key, _) in enumerate(conditions):
                effect = report[section][group][key]
                sign = 1 if xi == 0 else -1
                values = [sign * 100 * row[metric] for row in effect["by_seed"].values()]
                avg = sign * 100 * effect["mean"][metric]
                y = 3 - gi + (1 - ci) * .212
                color = colors[ci]
                ax.plot([min(values), max(values)], [y, y], color=color, lw=1.2)
                ax.scatter(values, [y] * len(values), facecolor="white", edgecolor=color, s=24, zorder=3)
                ax.scatter(avg, y, marker="D", color=color, s=21, zorder=4)
        ax.margins(x=.13)
        for ci, (_, caption) in enumerate(conditions):
            label(fig, left, .180 - ci * .042, caption, 9.5, colors[ci])
    label(fig, .045, .035, "差值均以完整输入为基准。易混种对由每个种子的验证集冻结 CLS 预先选出。", 10, MUTED)
    fig.savefig(folder / "comparison.png")


def main():
    args = arguments().parse_args()
    report = collect(args, FeatureCache(args.cache))
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    plot(args.output, report)


if __name__ == "__main__":
    main()
