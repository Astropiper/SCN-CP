"""Validation and test outcomes for the six preselected activation counts."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from plot_baselines import DENSE, DG, INK, MUTED, Figure, FigureCanvasAgg, axes, label
from summarize_baselines import read


def plot(folder):
    data = read(folder / "summary.json")
    rates = sorted(data["active"], key=int)
    ticks = [f"{data['active'][r]}\n{r}%" for r in rates]
    x = np.arange(len(rates))
    fig = Figure(figsize=(13, 8), dpi=155)
    FigureCanvasAgg(fig)
    label(fig, .045, .943, "2048 维投影中，保留多少个激活单元？", 20)
    label(fig, .045, .888, "CUB 200 类联合训练   /   种子 42、73   /   每档 1,822,592 个可训练参数   /   100% 为稠密对照", 11, MUTED)
    for col, (split, name, color) in enumerate((("validation", "验证集 · 1,200 张", DENSE),
                                                ("test", "测试集 · 5,794 张", DG))):
        left = .085 + col*.479
        label(fig, left-.04, .813, name, 14, color)
        for row, (metric, title) in enumerate((("binary", "二选一错误率 ↓"), ("top1", "Top-1 准确率 ↑"))):
            bottom = .55 - .39*row
            label(fig, left+.39, bottom+.263, title+"  (%)", 11, INK, "right")
            ax = axes(fig, [left, bottom, .39, .213], "y")
            d = data[split]
            ys = np.array([[100*d["records"][seed][r][metric] for r in rates] for seed in ("42", "73")])
            avg = ys.mean(axis=0)
            ax.vlines(x, ys.min(axis=0), ys.max(axis=0), color=color, alpha=.28, lw=1.5)
            for v, marker in zip(ys, ("o", "s")):
                ax.scatter(x, v, s=24, marker=marker, facecolors="white", edgecolors=color, zorder=3)
            ax.plot(x, avg, color=color, lw=2, marker="D", ms=5, zorder=4)
            ax.set_xticks(x, ticks)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.margins(x=.065, y=.13)
    label(fig, .045, .065, "横轴按档位排列，标注激活数量与目标比例。菱形为均值，空心圆和方块分别为种子 42、73。竖线连接同档两次结果。", 10, MUTED)
    label(fig, .045, .029, "每个种子用验证集 CLS 选出 25 对易混鸟种。按验证集二选一错误率选档，测试集用于复核。各图纵轴范围不同。", 10, MUTED)
    fig.savefig(folder / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
