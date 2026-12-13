"""Verify matched sparse-memory runs and report paired CUB outcomes."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from plot_baselines import DG, DENSE, FONT, INK, MUTED, Figure, FigureCanvasAgg, Line2D, axes, label
from run_correction import FeatureCache
from run_sparse_memory import GROUPS
from scn_cp.metrics import evaluate, evaluate_separation
from scn_cp.model import BirdClassifier
from scn_cp.protocol import make_protocol
from summarize_baselines import difference, means, pairing, read, scores


GROUP_LABELS = {"full": "完整输入", "random": "随机置零", "bottom": "Bottom-k 置零",
                "bottom-no-consolidation": "Bottom-k，无整理"}
COLORS = {"full": INK, "random": "#7893A4", "bottom": DENSE, "bottom-no-consolidation": DG}
COMPARISONS = {"bottom_vs_full": ("bottom", "full"), "bottom_vs_random": ("bottom", "random"),
               "bottom_vs_no_consolidation": ("bottom", "bottom-no-consolidation"),
               "bottom_light_vs_full": ("bottom-light", "full"),
               "bottom_light_vs_random_light": ("bottom-light", "random-light")}


def recheck(dest, config, metrics):
    """Load the finished model and re-evaluate it using the untouched official test cache."""
    args = config["arguments"]
    cache = FeatureCache(args["cache"])
    protocol = make_protocol(cache.labels, cache.is_train, args["base_classes"], args["classes_per_stage"],
                             args["validation_fraction"], args["seed"])
    state = torch.load(dest / "model.pt", map_location="cpu", weights_only=True)
    if state["class_order"] != config["class_order"] or state["encoder_cache"] != config["encoder_cache"]:
        raise ValueError(f"Checkpoint provenance differs at {dest}")
    model = BirdClassifier(**state["model_args"])
    model.load_state_dict(state["model_state_dict"])
    cpu = torch.device("cpu")
    seen_count = len(protocol.class_order)
    final = metrics["stages"][-1]
    accuracy = evaluate(model, cache, protocol.test_indices, protocol.class_to_column, seen_count,
                        cpu, args["batch_size"], final["first_new_column"])
    old_only = evaluate(model, cache, protocol.test_indices, protocol.class_to_column, final["first_new_column"],
                        cpu, args["batch_size"], 0)
    pair_stats = evaluate_separation(model, cache, protocol.validation_indices, protocol.test_indices,
                                     protocol.class_to_column, cpu, args["batch_size"], args["pair_count"])
    allowed_accuracy_delta = 0 if config["device"] == "cpu" else 2 / len(protocol.test_indices)
    observed = {"top1": accuracy["accuracy"], "binary": pair_stats["pairwise_error_rate"],
                "confusion": pair_stats["cross_species_confusion_rate"], "auc": pair_stats["pairwise_auc"]}
    reported = scores(metrics)
    if config["device"] == "cpu" and accuracy["class_accuracy"] != final["class_accuracy"]:
        raise ValueError(f"Checkpoint per-class accuracy differs at {dest}")
    for key, value in observed.items():
        tolerance = allowed_accuracy_delta if key == "top1" else (1e-9 if config["device"] == "cpu" else 0.002)
        if abs(value - reported[key]) > tolerance:
            raise ValueError(f"Checkpoint {key} differs at {dest}")
    return {"test_images": len(protocol.test_indices), "old_only_top1": old_only["accuracy"],
            "old_accuracy_gain_excluding_new_classes": old_only["accuracy"] - accuracy["old_accuracy"], **observed}


def summarize(folder, seeds, verify=False):
    records, paired, probes, checks = {}, {}, {}, {}
    for seed in seeds:
        reference = shared_budget = None
        record = records[seed] = {}
        for name in GROUPS:
            dest = folder / f"seed-{seed}" / name
            cfg, metrics = read(dest / "run.json"), read(dest / "metrics.json")
            shared = pairing(cfg, metrics)
            for key in ("memory_mask", "consolidation_epochs", "memory_drop_fraction"):
                del shared["arguments"][key]
            phase_config = cfg["sparse_memory"]
            observed = phase_config["mode"], phase_config["consolidation_epochs"], phase_config["drop_fraction"]
            if observed != GROUPS[name] or cfg["arguments"]["seed"] != seed or shared["split"] != "test":
                raise ValueError(f"Unexpected experimental arm or split at {dest}")
            if reference is None:
                reference = shared
            if shared != reference or not cfg["arguments"]["dg"] or not cfg["arguments"]["replay"]:
                raise ValueError(f"Protocol mismatch at {dest}")

            stages = metrics["stages"]
            memory = [s["memory_consolidation"] for s in stages]
            common = ("optimizer_steps", "new_train_draws", "replay_train_draws")
            budget = {
                key: [s[key] + phase[key] for s, phase in zip(stages, memory)]
                for key in common
            }
            for key in ("replay_samples_after_stage", "replay_bytes_after_stage"):
                budget[key] = [s[key] for s in stages]
            if shared_budget is None:
                shared_budget = budget
            if name != "bottom-no-consolidation" and budget != shared_budget:
                raise ValueError(f"Updates, draws or replay capacity differ at {dest}")
            if budget["replay_bytes_after_stage"] != shared_budget["replay_bytes_after_stage"]:
                raise ValueError(f"Replay bytes differ at {dest}")
            record[name] = dict(final=scores(metrics), budget=budget, stages=stages,
                                class_order=cfg["class_order"], parameters=cfg["trainable_parameters"])
            if verify:
                checks.setdefault(seed, {})[name] = recheck(dest, cfg, metrics)

        paired[seed] = {key: difference(record[a]["final"], record[b]["final"])
                        for key, (a, b) in COMPARISONS.items()}
        probes[seed] = {}
        for group in ("bottom", "bottom-light"):
            phases = [s["memory_consolidation"] for s in record[group]["stages"]]
            samples = [phase["scored_examples"] for phase in phases]
            probes[seed][group] = {
                method: {key: float(np.average([p["immediate_probe"][method][key] for p in phases], weights=samples))
                         for key in ("winner_retention", "prediction_agreement", "code_cosine")}
                for method in ("bottom", "random")
            }
    return dict(
        seeds=seeds, records=records, paired=paired, immediate_probe=probes, checkpoint_checks=checks,
        means={group: means([record[group]["final"] for record in records.values()]) for group in GROUPS},
        mean_delta={key: means([row[key] for row in paired.values()]) for key in COMPARISONS},
        mean_probe={group: {method: means([row[group][method] for row in probes.values()])
                            for method in ("bottom", "random")} for group in ("bottom", "bottom-light")},
    )


def plot(folder, data):
    figure = Figure(figsize=(11, 7.7), dpi=150, facecolor="white")
    FigureCanvasAgg(figure)
    title = "稀疏记忆对鸟种增量识别的影响"
    protocol = f'CUB 官方测试集  ·  DG＋回放  ·  种子 {"、".join(map(str, data["seeds"]))}'
    label(figure, .06, .949, title, 20)
    label(figure, .06, .895, protocol + "  ·  每图置零 128 或 26 个空间 token", 11, MUTED)
    labels = ("50% · 对完整", "50% · 对随机", "50% · 对无整理", "10% · 对完整", "10% · 对随机")
    names = ("top1", "old", "forgetting", "binary")
    captions = ("整体 Top-1 ↑", "旧类 Top-1 ↑", "旧类遗忘 ↓", "易混种二选一错误率 ↓")
    for i, (key, caption) in enumerate(zip(names, captions)):
        col, row = i % 2, i // 2
        left, bottom = .19 + col * .475, .51 - row * .31
        ax = axes(figure, [left, bottom, .25, .215], "x")
        label(figure, left - .13, bottom + .25, caption, 13)
        rows = [[100 * data["paired"][seed][comparison][key] for seed in data["seeds"]]
                for comparison in COMPARISONS]
        span = max(0.1, max(abs(x) for values in rows for x in values) * 1.18)
        ax.set(xlim=(-span, span), ylim=(-.55, 4.55))
        ax.set_yticks([4, 3, 2, 1, 0], labels, fontproperties=FONT)
        ax.axvline(0, color=INK, lw=.9)
        for j, values in enumerate(rows):
            y, avg = 4 - j, fmean(values)
            ax.plot([min(values), max(values)], [y, y], lw=1.5, color="#A3B9C8")
            ax.scatter(values, [y] * len(values), s=30, fc="white", ec=MUTED, zorder=3)
            ax.scatter(avg, y, marker="D", s=30, color=DENSE, zorder=4)
            ax.text(1.07, y, f"{avg:+.2f}", transform=ax.get_yaxis_transform(), va="center", color=INK)
    label(figure, .06, .085, "差值为 Bottom-k＋整理减去各对照（百分点）。空心圆表示各个种子，菱形和右侧数字表示种子均值。", 10, MUTED)
    label(figure, .06, .045, "完整输入、随机置零和 Bottom-k 组的训练步数相同。无整理组每阶段少训练两轮。", 10, MUTED)
    figure.savefig(folder / "comparison.png")

    figure = Figure(figsize=(11, 5.6), dpi=150, facecolor="white")
    FigureCanvasAgg(figure)
    label(figure, .06, .928, "全流程准确率与置零后的即时影响", 20)
    label(figure, .06, .864, protocol + "  ·  每图置零 128 / 256 个空间 token", 11, MUTED)
    left = axes(figure, [.10, .26, .48, .45], "y")
    label(figure, .10, .76, "各阶段 Top-1（%）", 13)
    for name in GROUP_LABELS:
        trajectories = [data["records"][seed][name]["stages"] for seed in data["seeds"]]
        seen = [stage["seen_classes"] for stage in trajectories[0]]
        values = np.array([[stage["accuracy"] for stage in row] for row in trajectories])
        left.plot(seen, 100 * values.mean(axis=0), color=COLORS[name], lw=1.9, marker="o", ms=3.3)
    left.set_xticks(seen[::2])
    left.set_xlabel("已见类别数", color=MUTED, fontproperties=FONT)
    handles = [Line2D([], [], color=COLORS[name], lw=2, label=GROUP_LABELS[name]) for name in GROUP_LABELS]
    left.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, prop=FONT, frameon=False)
    right = axes(figure, [.72, .26, .22, .45], "x")
    label(figure, .65, .76, "整理前，同模型上的置零影响", 13)
    right.set_yticks([1, 0], ["Top-k 保留率", "预测一致率"], fontproperties=FONT)
    right.set(xlim=(0, 100), ylim=(-.55, 1.55), xticks=[0, 25, 50, 75, 100])
    right.set_xlabel("百分比", color=MUTED, fontproperties=FONT)
    for method, offset in (("bottom", .14), ("random", -.14)):
        values = [100 * data["mean_probe"]["bottom"][method][key]
                  for key in ("winner_retention", "prediction_agreement")]
        right.barh(np.array([1, 0]) + offset, values, height=.23, color=COLORS[method])
        for y, value in zip(np.array([1, 0]) + offset, values):
            right.text(value - 2, y, f"{value:.1f}", color="white", fontsize=9, ha="right", va="center")
    label(figure, .06, .050, "即时影响在当阶段全部新训练图上评估。随机和 Bottom-k 都从同一次未置零前向结果出发。", 10, MUTED)
    figure.savefig(folder / "stages_and_probe.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--verify-checkpoints", action="store_true")
    args = parser.parse_args()
    data = summarize(args.folder, args.seeds, args.verify_checkpoints)
    (args.folder / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    plot(args.folder, data)
