"""Compare joint heads within seed, then average the paired differences."""
import argparse
from itertools import combinations
from pathlib import Path

from plot_baselines import DG, DENSE, FONT, GRID, INK, MUTED, Figure, FigureCanvasAgg, label
from run_cls import HEADS, METRICS, REFERENCES, read, write
from summarize_baselines import means

GROUPS = HEADS + REFERENCES
NAMES = ("CLS 线性", "CLS 多层感知机", "局部聚合 · 稠密", "局部聚合 · DG")
COLORS = ("#486485", "#785198", DENSE, DG)


def report(folder):
    data = read(folder / "records.json")
    records = data["records"]
    avg = {g: means([row[g] for row in records.values()]) for g in GROUPS}
    effects = {}
    for a, b in combinations(GROUPS, 2):
        paired = {seed: {k: row[b][k] - row[a][k] for k in METRICS} for seed, row in records.items()}
        effects[f"{b} minus {a}"] = dict(by_seed=paired, mean=means(list(paired.values())))
    write(folder / "summary.json", dict(data, means=avg, differences=effects))

    fig = Figure(figsize=(12, 7), dpi=150)
    FigureCanvasAgg(fig)
    label(fig, .04, .94, "冻结 DINOv2 后，四种分类方法的表现", 19)
    label(fig, .04, .88, "CUB-200-2011   /   5,794 张测试图   /   200 类联合训练   /   每组 1,500 步", 11, MUTED)
    for i, (key, title) in enumerate(zip(METRICS, ("Top-1 准确率 ↑", "二选一错误率 ↓", "互混率 ↓", "种对 AUC ↑"))):
        left, bottom = .16 + .48 * (i % 2), .54 - .385 * (i // 2)
        ax = fig.add_axes([left, bottom, .29, .23])
        label(fig, left - .12, bottom + .275, title + "  (%)", 13)
        for j, (group, color) in enumerate(zip(GROUPS, COLORS)):
            values = [row[group][key] * 100 for row in records.values()]
            ax.plot(values, [j, j], color=color, linewidth=2, zorder=2)
            for v, marker in zip(values, ("o", "s")):
                ax.scatter(v, j, s=44, marker=marker, color=color, edgecolor="white", zorder=3)
            ax.text(1.04, j, f"{avg[group][key]*100:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", color=color, weight="bold", fontsize=11)
        ax.set_yticks(range(4), NAMES, fontproperties=FONT, fontsize=11)
        ax.set_ylim(3.5, -.5)
        ax.margins(x=.1)
        ax.grid(axis="x", color=GRID)
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.spines[:].set_visible(False)
    label(fig, .04, .05, "圆点为种子 42，方块为种子 73，右列为两次均值。每个种子用验证集 CLS 选择 25 对易混鸟种，四组共用。", 10, MUTED)
    fig.savefig(folder / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
