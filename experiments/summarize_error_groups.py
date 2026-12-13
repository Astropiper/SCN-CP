"""Check post-training comparisons and summarize paired changes on fixed and targeted pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import DG, DENSE, INK, MUTED, label, axes
from refit_heads import BirdClassifier, FeatureCache, make_protocol, means, read, write
from scn_cp.metrics import evaluate, evaluate_separation

SOURCES = ("ce10", "dense10", "ce14", "rare14")
CONTRASTS = (
    ("head-direct", "source"), ("full-direct", "source"), ("random-direct", "source"),
    ("full-direct", "head-direct"), ("full-direct", "random-direct"), ("unchanged", "source"),
    ("full", "unchanged"), ("binary", "unchanged"), ("random", "unchanged"),
    ("binary", "full"), ("binary", "random"),
)


def verify(path, cache, run, report):
    """Re-read original tokens for each saved model, bypassing cached local descriptors."""
    args = read(Path(run["source"])/"run.json")["arguments"]
    p = make_protocol(cache.labels, cache.is_train, args["base_classes"], args["classes_per_stage"],
                      args["validation_fraction"], run["seed"])
    checks = {}
    cpu = torch.device("cpu")
    for arm, row in report["results"].items():
        file = Path(run["source"])/"model.pt" if arm == "source" else path/f"{arm}.pt"
        ck = torch.load(file, map_location=cpu, weights_only=True)
        assert ck["class_order"] == p.class_order.tolist() and ck["encoder_cache"] == cache.metadata
        model = BirdClassifier(**ck["model_args"])
        model.load_state_dict(ck["model_state_dict"])
        acc = evaluate(model, cache, p.test_indices, p.class_to_column, 200, cpu, 32, 190)
        sep = evaluate_separation(model, cache, p.validation_indices, p.test_indices, p.class_to_column,
                                  cpu, 32, 25, "patch-mean")
        assert row["class_accuracy"] == acc["class_accuracy"]
        assert [pair["class_ids"] for pair in sep["pairs"]] == report["fixed_pairs"]
        checks[arm] = dict(top1=acc["accuracy"], old=acc["old_accuracy"], new=acc["new_accuracy"],
                           binary=sep["pairwise_error_rate"], auc=sep["pairwise_auc"],
                           confusion=sep["cross_species_confusion_rate"], gap=sep["cosine_gap"])
        for k, v in checks[arm].items():
            assert abs(v-row["scores"][k]) < 1e-7, (path, arm, k)
    print("Verified", path, flush=True)
    return checks


def delta(a, b):
    return {k: a[k]-b[k] for k in a if k in b}


def collect(root, seeds, cache=None):
    records, checks = {}, {}
    for seed in seeds:
        values, effects, stats = {}, {}, {}
        reference = None
        for source in SOURCES:
            path = root/f"seed-{seed}"/source
            run, report = read(path/"run.json"), read(path/"metrics.json")
            assert run["seed"] == seed and report["evaluation_split"] == "test" and report["count"] == 5794
            assert run["training_source"] == "final_replay" and run["training_count"] == 1000
            assert run["source_steps"] == (2170 if source.endswith("14") else 1550)
            assert run["source_parameters"] == 1822592 and run["replay_bytes"] == 394760000
            fixed = {k: run[k] for k in ("class_order", "split_sha256", "encoder_cache", "readout",
                                         "training_labels", "cutoff_exclusive", "threads", "torch_version")}
            fixed["pairs"] = report["fixed_pairs"]
            if reference is None:
                reference = fixed
            assert reference == fixed and len(fixed["pairs"]) == 25
            groups, tr = run["groups"], run["training"]
            matched = {(v["separation"]["steps"], v["separation"]["draws"])
                       for k, v in tr.items() if k != "unchanged"}
            assert len(matched) == 1 and tr["unchanged"]["separation"]["steps"] == 0
            assert len({s["head"]["initial_sha256"] for s in tr.values() if "head" in s}) == 1
            for s in tr.values():
                if "head" in s:
                    h = s["head"]
                    assert (h["steps"], h["draws"], h["parameters"]) == (640, 20000, 409600)
            assert len({g["anchor"] for g in groups}) == len(groups)
            pairs = set(map(tuple, run["target_pairs"]))
            steps, draws = matched.pop()
            stats[source] = dict(errors=run["remaining_errors"], groups=len(groups), target_pairs=len(pairs),
                                 fixed_hits=len(pairs & set(map(tuple, fixed["pairs"]))),
                                 neighbors=sum(len(g["neighbors"]) for g in groups),
                                 shared_with_random=sum(len(set(g["neighbors"]) & set(g["random"])) for g in groups),
                                 steps=steps, draws=draws, parameters={k: v["separation"]["parameters"]
                                                                     for k, v in tr.items()})
            for arm, entry in report["results"].items():
                row = dict(entry["scores"])
                row.update({"target_"+k: v for k, v in entry.get("target", {}).items()})
                if groups:
                    row["anchor_rival_cosine"] = entry["anchor_rival_cosine"]
                    row["anchors_correct"] = entry["anchors_correct"]
                values[source+"/"+arm] = row
            for a, b in CONTRASTS:
                effects[f"{source}/{a}_vs_{b}"] = delta(values[source+"/"+a], values[source+"/"+b])
            if cache is not None:
                checks[str(path)] = verify(path, cache, run, report)
        for a, b in (("rare14", "ce14"), ("ce14", "ce10"), ("rare14", "ce10"), ("ce10", "dense10")):
            for arm in report["results"]:
                # Training-triggered pairs differ across source checkpoints. Compare fixed pairs only.
                change = delta(values[a+"/"+arm], values[b+"/"+arm])
                effects[f"{a}_vs_{b}/{arm}"] = {k: v for k, v in change.items()
                                                 if not k.startswith(("target_", "anchor"))}
        records[seed] = dict(scores=values, effects=effects, counts=stats)
    if checks:
        write(root/"crosscheck.json", checks)

    def average(key):
        result = {}
        for name in records[seeds[0]][key]:
            rows = [s[key][name] for s in records.values()]
            common = set.intersection(*(set(r) for r in rows))
            result[name] = means([{k: v for k, v in r.items() if k in common} for r in rows])
        return result

    return dict(seeds=seeds, by_seed=records, means=average("scores"), mean_effects=average("effects"),
                note="Equal seed weights. After minus before, fractions. Target pairs are source-specific.")


def plot(root, data):
    fig = Figure(figsize=(12.6, 9.2), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .042, .953, "DG 低频惩罚与错图分组训练", 21)
    seeds = "、".join(map(str, data["seeds"]))
    label(fig, .043, .908, f"CUB  ·  200 类  /  5,794 张测试图  /  种子 {seeds} 等权均值  /  固定 25 对由验证集的 patch 均值选出", 11, MUTED)

    def table(top, title, cols, rows):
        label(fig, .043, top, title, 14.5)
        xs = np.linspace(.335, .91, len(cols))
        for x, (_, caption, _) in zip(xs, cols):
            label(fig, x, top-.044, caption, 10.5, MUTED, "center")
        for i, (name, caption) in enumerate(rows):
            y = top-.083-.039*i
            if i % 2 == 0:
                fig.add_artist(Rectangle((.035, y-.019), .93, .038, transform=fig.transFigure,
                                         fc="#F0F5F8", ec="none", zorder=-1))
            label(fig, .046, y, caption, 11.5)
            values = data["means"][name]
            for x, (key, _, scale) in zip(xs, cols):
                v = values.get(key)
                txt = "—" if v is None else (f"{100*v:.2f}" if scale else f"{v:.4f}")
                label(fig, x, y, txt, 11.5, DENSE if key == "top1" else INK, "center")

    overall = [("top1", "Top-1 ↑", True), ("binary", "固定对错误 ↓", True)]
    table(.847, "01    常规训练结束时的表现",
          overall + [("within", "同种余弦", False), ("between", "异种余弦", False),
                     ("within_overlap", "同种重叠", True), ("between_overlap", "异种重叠", True)],
          [("ce10/source", "10 轮交叉熵"), ("ce14/source", "14 轮交叉熵"), ("rare14/source", "14 轮，后 7 轮加低频惩罚")])
    table(.622, "02    从低频惩罚模型出发，先看直接更新，再比较统一续训全分类头后的结果",
          overall + [("old", "旧类 ↑", True), ("new", "新类 ↑", True),
                     ("target_binary_error", "目标对错误 ↓", True), ("target_auc", "目标对 AUC ↑", True)],
          [("rare14/source", "原模型"), ("rare14/head-direct", "近邻组，仅更新头"),
           ("rare14/random-direct", "随机组，更新投影与头"), ("rare14/full-direct", "近邻组，更新投影与头"),
           ("rare14/unchanged", "仅均衡续训头"), ("rare14/full", "近邻全类训练后均衡续训头"),
           ("rare14/binary", "近邻二分类后均衡续训头"), ("rare14/random", "随机二分类后均衡续训头")])
    label(fig, .043, .218, "03    近邻组减随机组的 Top-1 差值（百分点）", 13)
    label(fig, .045, .163, "直接全类训练", 10.5)
    label(fig, .045, .122, "二分类后续训头", 10.5)
    ax = axes(fig, [.20, .1015, .43, .082], "x")
    ax.axvline(0, color=INK, lw=.9)
    ax.set(ylim=(-.5, 1.5), yticks=[])
    for y, name in enumerate(("binary_vs_random", "full-direct_vs_random-direct")):
        key = "rare14/"+name
        delta_mean = 100*data["mean_effects"][key]["top1"]
        points = [100*s["effects"][key]["top1"] for s in data["by_seed"].values()]
        ax.barh(y, delta_mean, height=.35, color=DENSE if delta_mean >= 0 else DG)
        ax.scatter(points, [y]*len(points), s=36, facecolor="white", edgecolor=INK, zorder=3)
        label(fig, .648, .122+.041*y, f"{delta_mean:+.3f}", 11)
    ax.margins(x=.14)
    label(fig, .733, .161, "横条为均值，圆点为各种子。", 10, MUTED)
    label(fig, .733, .12, "两种抽样使用相同错图和组大小。", 10, MUTED)
    label(fig, .043, .032, "除余弦和差值外，表内数值均为 %。错误指二选一错误率。目标对由回放错图确定，表中用这些物种的独立测试图评分。", 10, MUTED)
    fig.savefig(root/"comparison.png")


def plot_base(root, seeds):
    rows = [(s, read(root/f"seed-{s}"/"base-rare14"/"metrics.json")) for s in seeds]
    fig = Figure(figsize=(12, 2.1+2.6*len(rows)), dpi=150)
    FigureCanvasAgg(fig)
    height = fig.get_figheight()
    label(fig, .04, 1-.35/height, "基础 100 类   /   低频惩罚后按训练错图分组", 18)
    label(fig, .04, 1-.78/height, "每个种子独立比较。左图为 Top-1 变化，右图为验证集选出的 25 对二选一错误率变化，单位为百分点。", 11, MUTED)
    arms = [("head-direct", "只更新头"), ("random-direct", "随机组全类训练"),
            ("full-direct", "近邻组全类训练"), ("unchanged", "只续训头"),
            ("full", "全类训练后续训头"), ("binary", "二分类后续训头"), ("random", "随机二分类后续训头")]
    for i, (seed, info) in enumerate(rows):
        y = 1-(1.26+2.6*i)/height
        source = info["results"]["source"]["scores"]
        label(fig, .04, y, f'种子 {seed}    /    {len(info["groups"])} 组    /    原 Top-1 {source["top1"]:.2%}    /    原二选一错误率 {source["binary_error"]:.2%}', 12)
        for j, (metric, direction) in enumerate((("top1", 1), ("binary_error", -1))):
            ax = axes(fig, [.206+.395*j, y-2.02/height, .35, 1.8/height], "x")
            ax.set(yticks=[], ylim=(-.5, len(arms)-.5))
            ax.axvline(0, color=INK, lw=.8)
            vals = [100*info["effects"][arm]["delta"][metric] for arm, _ in arms]
            pad = max(.02, max(map(abs, vals))*.25)
            ax.set_xlim(min(0, min(vals))-pad, max(0, max(vals))+pad)
            for index, ((arm, caption), value) in enumerate(zip(arms, vals)):
                level = len(arms)-index-1
                if not j:
                    label(fig, .043, y-(.22+1.8*(index+.5)/len(arms))/height, caption, 10.5)
                color = DENSE if value*direction > 0 else DG
                ax.barh(level, value, color=color, height=.48)
                ax.annotate(f"{value:+.2f}", (value, level), xytext=(4 if value >= 0 else -4, 0),
                            textcoords="offset points", ha="left" if value >= 0 else "right", va="center",
                            color=INK, fontsize=9)
    label(fig, .04, .32/height, "前四项与原模型比，后三项与只续训头比。绿色代表改善，橙色代表变差。各阶段只在当时已见的 100 类上预测。", 10, MUTED)
    fig.savefig(root/"base-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true", help="Recompute all scores from original patch tokens.")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    args = parser.parse_args()
    seeds = sorted(int(p.name.split("-")[1]) for p in args.folder.glob("seed-*") if p.is_dir())
    if not seeds:
        parser.error("Expected at least one completed seed directory")
    report = collect(args.folder, seeds, FeatureCache(args.cache) if args.verify else None)
    write(args.folder/"summary.json", report)
    plot(args.folder, report)
    if all((args.folder/f"seed-{s}"/"base-rare14"/"metrics.json").exists() for s in seeds):
        plot_base(args.folder, seeds)
