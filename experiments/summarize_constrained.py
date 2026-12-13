"""Aggregate within-seed contrasts for the constrained group study."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from plot_baselines import DENSE, DG, INK, MUTED, axes, label
from run_constrained import ARMS, read, write

CONTRASTS = {
    "errors_vs_source": ("errors", "source"), "all_vs_source": ("all", "source"),
    "margin_vs_source": ("margin", "source"), "all_vs_random": ("all", "random"),
    "all_vs_margin": ("all", "margin"), "all_vs_errors": ("all", "errors"),
    "margin_vs_errors": ("margin", "errors"), "reference_vs_errors": ("reference", "errors"),
    "balanced_vs_errors": ("balanced", "errors"), "all_vs_no_reference": ("all", "balanced_margin"),
    "all_vs_no_balance": ("all", "ref_margin"), "all_vs_no_margin": ("all", "ref_balanced"),
}


def difference(a, b):
    return {k:v-b[k] for k,v in a.items() if k in b}


def mean_rows(rows):
    # Omit an undefined directional metric only for seeds with no source errors.
    values = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            values[key].append(value)
    return {k:fmean(v) for k,v in values.items()}


def summarize(path):
    info, metrics = read(path/"run.json"), read(path/"metrics.json")
    checks = read(path/"crosscheck.json")
    assert set(checks) == set(metrics["test"]["scores"]) == {"source", *ARMS}
    groups, training = info["groups"], info["training"]
    steps = info["settings"]["steps"]
    for name, stats in training.items():
        assert stats["steps"] in (0, steps)
        if stats["steps"]:
            assert stats["parameters"] == 1312768 + len(info["class_order"])*2048
        for batch in stats["batches"]:
            weights = batch["groups"]
            assert abs(sum(weights.values())-1.) < 1e-8
            if ARMS[name].balanced:
                totals, freq = Counter(), Counter()
                for i, w in weights.items():
                    g = groups[int(i)]
                    pair = tuple(sorted((g["a"], g["b"])))
                    totals[pair] += w
                    freq[pair] += 1
                assert max(freq.values()) <= 2 and max(totals.values())-min(totals.values()) < 1e-8
    rows = dict(errors=info["errors"], error_groups=sum(g["error"] for g in groups),
                margin_groups=sum(not g["error"] for g in groups), directions=len(metrics["directions"]),
                missing_reference=sum(g["reference"] is None for g in groups), replay_bytes=info["replay_bytes"],
                steps={n:s["steps"] for n,s in training.items()}, draws={n:s["draws"] for n,s in training.items()},
                forwards={n:s["forwards"] for n,s in training.items()})
    rows["probe"] = read(path/"probe.json")
    for split in ("validation", "test"):
        scores = metrics[split]["scores"]
        effects = {k:difference(scores[a], scores[b]) for k,(a,b) in CONTRASTS.items()}
        if split == "test" and path.name.endswith("rare14") and steps == 5:
            matched = read(path/"margin-control.json")
            effects["margin_vs_random_correct"] = matched["margin_minus_random"]
            scores["random_correct"] = matched["mean"]
        rows[split] = dict(scores=scores, effects=effects)
    return rows


def aggregate(records):
    result = dict(seeds=list(records), directional_seeds=[s for s,r in records.items() if r["directions"]])
    result["probe"] = {k:mean_rows([r["probe"][k] for r in records.values()])
                       for k in next(iter(records.values()))["probe"]}
    for split in ("validation", "test"):
        result[split] = {}
        for field in ("scores", "effects"):
            first = next(iter(records.values()))[split][field]
            assert all(set(r[split][field]) == set(first) for r in records.values())
            result[split][field] = {k:mean_rows([r[split][field][k] for r in records.values()]) for k in first}
    return result


def collect(root):
    results = {}
    for case in ("rare14", "base-rare14", "long-base", "ce10", "dense10", "ce14"):
        long = case == "long-base"
        folder = root/case if long else root
        group = "base-rare14" if long else case
        paths = {int(p.name[5:]):p/group for p in folder.glob("seed-*") if (p/group).is_dir()}
        if not paths:
            continue
        records = {s:summarize(paths[s]) for s in sorted(paths)}
        cohorts = dict(all=aggregate(records))
        for name, old in (("previous", True), ("new", False)):
            subset = {s:r for s,r in records.items() if (s in (42,73)) == old}
            if subset:
                cohorts[name] = aggregate(subset)
        results[case] = dict(by_seed=records, cohorts=cohorts)
    if "long-base" in results:
        for s, long in results["long-base"]["by_seed"].items():
            short = results["base-rare14"]["by_seed"][s]
            assert short["test"]["scores"]["source"] == long["test"]["scores"]["source"]
            long["twenty_minus_five"] = {k:difference(v, short["test"]["scores"][k])
                                          for k,v in long["test"]["scores"].items()}
    return results


def overview(root, data):
    main = data["rare14"]
    cohort = main["cohorts"]["all"]
    values = cohort["test"]["scores"]
    fig = Figure(figsize=(12.2, 8.5), dpi=150)
    FigureCanvasAgg(fig)
    label(fig, .045, .95, "200 类回放纠错   /   三项约束的配对比较", 19)
    label(fig, .046, .902, f'CUB  ·  5,794 张测试图  /  14 轮低频惩罚 DG  /  {len(cohort["seeds"])} 个种子等权  /  每组最多更新 5 步', 11, MUTED)
    names = {"source": "原模型", "errors": "只用错图", "reference": "错图 + 同类参考",
             "balanced": "错图 + 种对均衡", "ref_balanced": "错图 + 参考 + 均衡",
             "margin": "错图 + 低分差", "ref_margin": "错图 + 参考 + 低分差",
             "balanced_margin": "错图 + 均衡 + 低分差", "all": "错图 + 三项约束",
             "random": "三项约束，随机抽 B", "margin_only": "只用低分差，含参考与均衡",
             "random_correct": "错图 + 随机判对图"}
    cols = {"top1": "Top-1 ↑", "old": "旧类 ↑", "new": "新类 ↑", "binary_error": "二选一错 ↓",
            "auc": "种对 AUC ↑", "anchor_recall": "A 召回 ↑", "rival_recall": "B 召回 ↑"}
    xs = np.linspace(.32, .915, len(cols))
    label(fig, .047, .836, "训练方式", 11, MUTED)
    for x, text in zip(xs, cols.values()):
        label(fig, x, .836, text, 10.5, MUTED, "center")
    for i, (k, caption) in enumerate(names.items()):
        y = .793-.037*i
        color = "#E2F3EF" if k in ("all", "margin") else ("#F0F4F8" if i % 2 == 0 else "#FFFFFF")
        fig.add_artist(Rectangle((.037, y-.018), .924, .036, transform=fig.transFigure,
                                 fc=color, ec="none", zorder=-1))
        label(fig, .047, y, caption, 10.4)
        for x, key in zip(xs, cols):
            label(fig, x, y, f'{values[k][key]*100:.2f}', 10.8, DENSE if key=="top1" else INK, "center")
    label(fig, .046, .333, "表内单位为 %。固定 25 对用于二选一和 AUC。A 为错图真实物种，B 为误判物种，两列召回只统计有可用错图的种子。", 9.6, MUTED)
    label(fig, .046, .269, "加入低分差图相对只用错图的变化（百分点）", 13.5)
    for j,(metric,title) in enumerate((("top1","Top-1 ↑"), ("binary_error","二选一错 ↓"))):
        x0 = .116+.478*j
        ax = axes(fig, [x0,.095,.326,.123], "x")
        ax.axvline(0, color=INK, lw=.8)
        ax.set(ylim=(-.5, len(main["by_seed"])-.5))
        ax.set_yticks(range(len(main["by_seed"])), list(reversed(main["by_seed"])))
        for i, rec in enumerate(reversed(list(main["by_seed"].values()))):
            delta = rec["test"]["effects"]["margin_vs_errors"][metric]*100
            color = DENSE if (delta > 0) == (j == 0) else DG
            ax.barh(i, delta, color=color, height=.54)
        label(fig, x0+.36, .155, title, 10.5, INK, "center")
    label(fig, .046, .021, "左侧标签为种子。绿色代表改善，橙色代表变差。种子 307 没有可用错图，只用错图时保留原模型。", 9.5, MUTED)
    fig.savefig(root/"comparison.png")


def base_plot(root, data):
    fig = Figure(figsize=(11.8, 6.2), dpi=150)
    FigureCanvasAgg(fig)
    label(fig, .045, .934, "基础 100 类   /   更新步数与双向误判", 19)
    label(fig, .046, .86, "低频惩罚 DG  ·  A 为错图真实物种，B 为误判物种。每个种子在原始错图对应的有向物种对上平均。", 10.5, MUTED)
    header = ("更新步数", "训练方式", "Top-1 ↑", "二选一错 ↓", "A 召回 ↑", "B 召回 ↑", "A → B ↓", "B → A ↓")
    xs = (.081, .235, .387, .493, .605, .716, .825, .925)
    for x, text in zip(xs, header):
        label(fig, x, .771, text, 10.5, MUTED, "center")
    methods = [("errors","只用错图"), ("margin","错图 + 低分差"), ("all","错图 + 三项约束")]
    rows = [(0, "base-rare14", "source", "原模型")]
    rows += [(step, case, name, title) for step,case in ((5,"base-rare14"), (20,"long-base"))
             for name,title in methods]
    for i,(steps,case,name,title) in enumerate(rows):
        y = .70-.075*i
        if i in (1,4):
            fig.add_artist(Rectangle((.035,y-.182),.936,.217, transform=fig.transFigure, ec="none",
                                     fc="#ECF6F4" if i==1 else "#F2F5F8", zorder=-1))
        scores = data[case]["cohorts"]["all"]["test"]["scores"][name]
        vals = [scores[k]*100 for k in ("top1","binary_error","anchor_recall","rival_recall","a_to_b","b_to_a")]
        for j,(x, text) in enumerate(zip(xs,[str(steps),title,*[f"{x:.2f}" for x in vals]])):
            label(fig, x, y, text, 11, DENSE if j==6 else DG if j==7 else INK, "center")
    label(fig, .046, .139, "除步数外单位为 %。整体与固定 25 对按 6 个种子平均，后四列按有错图的 5 个种子平均，箭头列为全类预测下的误判率。", 9.6, MUTED)
    label(fig, .046, .072, "每一步对当轮全部组计算一次加权损失。无合格组时跳过。基础与末阶段实验从各自原始模型独立出发。", 9.6, MUTED)
    fig.savefig(root/"base-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    data = collect(root)
    write(root/"summary.json", data)
    overview(root, data)
    if "long-base" in data:
        base_plot(root, data)
