"""Plot capacity curves and paired effects from a verified capacity report."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from plot_baselines import DG, DENSE, FONT, GRID, INK, MUTED, Figure, FigureCanvasAgg, axes, label
from summarize_baselines import read

STYLES = {"linear": ("CLS 线性参照", "#8396A6", None), "mlp": ("CLS MLP", "#7555A1", "s"),
          "dense": ("稠密", DENSE, "o"), "dg": ("DG", DG, "D")}
PANELS = (("top1", "Top-1 准确率 ↑"), ("binary", "二选一错误率 ↓"), ("confusion", "互混率 ↓"),
          ("auc", "种对 AUC ↑"), ("gap", "类内与类间余弦间隔"))


def plot(folder):
    data = read(folder / "summary.json")["widths"]
    widths = sorted(data, key=int)
    rows = [data[w] for w in widths]
    fig = Figure(figsize=(14, 8.7), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .042, .947, "分类器容量与易混鸟种识别", 21)
    label(fig, .042, .893, "冻结 DINOv2  ·  CUB 全部 200 类联合训练  ·  5,794 张测试图  ·  种子 42、73 等权平均", 11, MUTED)
    handles = [Line2D([], [], color=c, marker=m, lw=2, ls="-" if m else "--", label=n)
               for n, c, m in STYLES.values()]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.974, .945),
               prop=FONT, ncol=4, frameon=False, labelcolor=INK, columnspacing=1.6)
    x = np.arange(len(widths))
    for i, (metric, title) in enumerate(PANELS):
        left, bottom = .072 + (i % 3)*.316, .545 - (i // 3)*.389
        label(fig, left-.03, bottom+.293, title + ("  (%)" if metric != "gap" else ""), 13)
        ax = axes(fig, [left, bottom, .252, .245], "y")
        for kind, (_, color, marker) in STYLES.items():
            y = np.array([r["means"][kind][metric] for r in rows])
            if metric != "gap":
                y *= 100
            ax.plot(x, y, lw=2 if marker else 1.4, ls="-" if marker else "--", marker=marker,
                    color=color, markersize=6, markeredgecolor="white", markeredgewidth=.65)
        ax.set_xticks(x, widths)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=.13)
    label(fig, .674, .449, "DG 相对稠密的差值（百分点）", 13)
    xs = [.696, .755, .836, .927]
    for xx, t in zip(xs, ("宽度", "激活数", "Top-1", "二选一错误率")):
        label(fig, xx, .395, t, 10, MUTED, "center")
    for i, (w, r) in enumerate(zip(widths, rows)):
        y = .354 - .04*i
        if i % 2 == 0:
            fig.add_artist(Rectangle((.673, y-.019), .302, .038, transform=fig.transFigure,
                                     fc="#F0F5F7", ec="none", zorder=-1))
        d = r["contrasts"]["dg - dense"]["mean"]
        for xx, t in zip(xs, (w, str(r["active"]), f"{100*d['top1']:+.2f}", f"{100*d['binary']:+.2f}")):
            label(fig, xx, y, t, 11, INK, "center")
    label(fig, .042, .071, "横轴为稠密与 DG 的投影宽度。MLP 按各档可训练参数量匹配，虚线为固定线性分类器。", 10.5, MUTED)
    label(fig, .042, .037, "每个种子在验证集选出 25 对易混鸟种。二选一只比较对应两类的得分，互混率按 200 类预测统计。", 10.5, MUTED)
    fig.savefig(folder / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
