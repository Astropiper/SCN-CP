"""Paired final scores and incremental trajectories for the four controls."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = "#173249", "#516879", "#DCE6EC"
DENSE, DG = "#00736B", "#AF4B1E"
MODES = {"joint": "常规监督学习", "replay": "增量学习＋回放"}
FONT_PATH = Path("/System/Library/Fonts/STHeiti Light.ttc")
FONT = (FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else
        FontProperties(family=[f for f in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "DejaVu Sans")
                               if f in fontManager.get_font_names()] or ["sans-serif"]))


def label(fig, x, y, text, size=11, color=INK, align="left"):
    fig.text(x, y, text, fontproperties=FONT, fontsize=size, color=color, ha=align, va="center")


def canvas(data, title, height):
    fig = Figure(figsize=(13, height), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    cfg = data["settings"]
    split = cfg["split"]
    sample = "官方测试集" if split == "test" else "小缓存验证集"
    seeds = "、".join(map(str, data["seeds"]))
    source = " · 仅用空间 patch" if cfg["arguments"].get("descriptor_source") == "patch-only" else ""
    label(fig, .04, .946, title, 20)
    label(fig, .04, .893, f'CUB  ·  {cfg["seen_classes"][-1]} 类{source}     /     {sample} {cfg["split_sizes"][split]:,} 张'
          f'     /     种子 {seeds} 等权平均     /     各组可训练参数 {cfg["trainable_parameters"]:,} 个', 11, MUTED)
    return fig


def axes(fig, bounds, grid):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelcolor=MUTED)
    ax.grid(axis=grid, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    return ax


def overview(folder, data):
    fig = canvas(data, "鸟种识别基线   /   常规监督学习与有回放的增量学习", 7.0)
    cols = [("top1", "Top-1 ↑"), ("binary", "二选一错误 ↓"), ("confusion", "互混 ↓"),
            ("auc", "种对 AUC ↑"), ("old", "旧类 ↑"), ("new", "新类 ↑"), ("forgetting", "遗忘 ↓")]
    xs = [.302, .424, .53, .64, .742, .834, .927]
    label(fig, .049, .816, "训练方式", color=MUTED)
    label(fig, .189, .816, "读出", color=MUTED)
    for x, (_, caption) in zip(xs, cols):
        label(fig, x, .816, caption, 10.5, MUTED, "center")
    for i, (mode, caption) in enumerate(MODES.items()):
        y = .744 - .153*i
        fig.add_artist(Rectangle((.037, y-.099), .926, .135, transform=fig.transFigure,
                                 fc=("#EFF5F8" if i % 2 == 0 else "#FAFBFC"), ec="none", zorder=-1))
        label(fig, .049, y-.032, caption, 11.8)
        for j, (kind, text, color) in enumerate([("dense", "稠密", DENSE), ("dg", "DG", DG)]):
            row = data["means"][mode+"-"+kind]
            label(fig, .189, y-j*.064, text, 11, color)
            for x, (key, _) in zip(xs, cols):
                val = row[key]
                label(fig, x, y-j*.064, "—" if val is None else f"{100*val:.2f}", 11.5,
                      color if key in ("top1", "binary") else INK, "center")
    count = data["settings"]["arguments"]["pair_count"]
    label(fig, .046, .449, f"准确率、错误率、互混率和 AUC 用 % 表示，遗忘用百分点表示。每个种子共用验证集选出的 {count} 对易混种。", 10, MUTED)
    for offset, metric, title in [(0, "top1", "Top-1 变化   /   越高越好"), (.49, "binary", "二选一错误率变化   /   越低越好")]:
        label(fig, .044+offset, .365, title, 13.5)
        ax = axes(fig, [.16+offset, .133, .247, .18], "x")
        points = [[100*r["dg_in_"+mode][metric] for r in data["paired_effects"].values()] for mode in MODES]
        limit = max(.1, np.max(np.abs(points))*1.14)
        ax.set(xlim=(-limit, limit), ylim=(-.5, len(MODES)-.5))
        ax.set_yticks(range(len(MODES)-1, -1, -1), MODES.values(), fontproperties=FONT)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.axvline(0, color=INK, lw=1)
        for i, values in enumerate(points):
            y = len(MODES)-1-i
            avg = np.mean(values)
            ax.plot([min(values), max(values)], [y, y], color="#8AA2B0", lw=1.6)
            ax.scatter(values, [y]*len(values), s=36, color="white", edgecolor=MUTED, zorder=3)
            ax.scatter(avg, y, marker="D", s=39, color=DG, zorder=4)
            ax.text(1.04, y, f"{avg:+.2f}", transform=ax.get_yaxis_transform(), va="center", color=DG)
    label(fig, .046, .034, "变化量为同条件下 DG 减稠密的差值（百分点）。空心圆表示各个种子，菱形和右侧数字表示均值。", 10, MUTED)
    fig.savefig(folder / "comparison.png")


def trajectories(folder, data):
    fig = canvas(data, "有回放的增量学习   /   随已见类别增加，准确率如何变化？", 7.6)
    counts = data["settings"]["seen_classes"]
    for i, (key, caption) in enumerate([("accuracy", "已见全部类别"), ("old_accuracy", "旧类"), ("new_accuracy", "新类")]):
        x0 = .075+.317*i
        label(fig, x0, .76, caption+"  Top-1（%）", 13)
        ax = axes(fig, [x0, .23, .255, .47], "y")
        start = 1 if key != "accuracy" else 0
        for kind, color, marker in (("dense", DENSE, "o"), ("dg", DG, "^")):
            curves = [[s[key] for s in row["replay-"+kind][start:]] for row in data["curves"].values()]
            ax.plot(counts[start:], 100*np.mean(curves, axis=0), color=color,
                    marker=marker, ms=4.8, lw=1.9)
        low = min(min(line.get_ydata()) for line in ax.lines)
        high = max(max(line.get_ydata()) for line in ax.lines)
        ax.set_ylim(max(0, low-1), min(101, high+1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xticks(counts[::max(1, len(counts)//5)])
        ax.set_xlabel("已见类别数", fontproperties=FONT, labelpad=7, color=MUTED)
    handles = [Line2D([], [], color=c, marker=marker, lw=2, label=name)
               for c, marker, name in ((DENSE, "o", "稠密"), (DG, "^", "DG"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .093), ncol=2, frameon=False,
               prop=FONT, handlelength=3.2, columnspacing=3.5)
    label(fig, .04, .035, "每阶段在所有已见类中预测。新旧类从第一次增量开始分别统计。三张图的纵轴范围不同。", 10, MUTED)
    fig.savefig(folder / "stages.png")


def plot(folder, data):
    overview(folder, data)
    trajectories(folder, data)
