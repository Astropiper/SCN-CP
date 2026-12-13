"""Show paired error changes and cumulative unique spiking units."""

import json
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np


folder = Path(sys.argv[1])
data = json.loads((folder / "summary.json").read_text())
means, steps = data["means"], data["steps"]
ink, muted, grid = "#12354a", "#50697d", "#dce6ec"
teal, orange = "#007b74", "#b55223"
path = Path("/System/Library/Fonts/STHeiti Light.ttc")
font = FontProperties(fname=str(path)) if path.is_file() else FontProperties(family="sans-serif")
fig = Figure(figsize=(12.2, 6.4), dpi=145, facecolor="white")
FigureCanvasAgg(fig)


def label(x, y, value, size=10.5, color=ink, align="left"):
    fig.text(x, y, value, fontproperties=font, ha=align, va="center", fontsize=size, color=color)


def panel(bounds, axis):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.grid(axis=axis, color=grid, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=muted, labelsize=10, pad=7)
    return ax


def key(x, y, caption, color, marker):
    fig.add_artist(Line2D([x], [y], ls="", marker=marker, markersize=6, color=color,
                          transform=fig.transFigure))
    label(x+.013, y, caption, 10, muted)


seeds = "、".join(map(str, data["seeds"]))
label(.04, .92, "脉冲竞争能否帮助 DG 区分易混鸟种？", 21)
label(.04, .85, f"CUB-200-2011    /    DINOv2 ViT-B/14    /    种子 {seeds}    /    5,794 张测试图", 11, muted)
fig.add_artist(Line2D([.04, .96], [.802, .802], lw=1, color=grid, transform=fig.transFigure))
label(.04, .74, "易混种二选一错误率（%）", 14)
label(.04, .68, "同一种子下各组共用 25 对物种，数值越低越好。", 10, muted)
label(.545, .74, "每张图累计发放过的单元数", 14)
label(.545, .68, "每步最多 205 个单元发放，同一单元只计一次。", 10, muted)

a = panel([.176, .232, .295, .386], "x")
groups = (("analog-free", "连续 · 不限"), ("analog-topk", "连续 · 最终限制"),
          ("lif-free", "脉冲 · 不限"), ("lif-readout", "脉冲 · 最终限制"),
          ("lif-step", "脉冲 · 每步限制"), ("lif-both", "脉冲 · 两处限制"))
vals = [means[k]["binary"]*100 for k, _ in groups]
lower, upper = np.floor(min(vals)-.4), np.ceil(max(vals)+.95)
a.set(ylim=(-.55, 5.55), xlim=(lower, upper), yticks=[], xticks=np.arange(lower, upper+.1, 1))
for i, ((name, caption), value) in enumerate(zip(groups, vals)):
    y = 5-i
    c = teal if name.endswith("free") else orange
    a.text(-.07, y, caption, transform=a.get_yaxis_transform(), fontproperties=font,
           color=ink, fontsize=10.5, ha="right", va="center")
    a.plot([lower, value], [y, y], color=c, alpha=.35, lw=2.2)
    a.scatter(value, y, s=54, color=c, edgecolor="white", zorder=3)
    a.text(value+.04*(upper-lower), y, f"{value:.2f}", color=c, fontsize=10, va="center")
key(.083, .137, "无显式 Top-k", teal, "o")
key(.284, .137, "使用 Top-k", orange, "o")

b = panel([.585, .232, .369, .386], "y")
end = steps + 1.55
ticks = list(range(1, steps+1, max(1, steps//8))) + [end]
b.set_xticks(ticks, [str(t) for t in ticks[:-1]] + ["读出"], fontproperties=font)
b.set(xlim=(.8, end+1.0), ylim=(0, max(means["lif-step"]["participating"],
                                      means["lif-both"]["participating"])*1.16))
for name, c, marker in (("lif-step", teal, "o"), ("lif-both", orange, "D")):
    ys = means[name]["cumulative_units"]
    final = means[name]["readout_units"]
    b.plot(range(1, steps+1), ys, color=c, marker=marker, markersize=4.6, linewidth=2)
    b.plot([steps, end], [ys[-1], final], color=c, ls="--", lw=1.6)
    b.scatter(end, final, color=c, s=30, marker=marker)
    b.text(end+.16, final, f"{final:.0f}", va="center", color=c, fontsize=10.5)
key(.601, .137, "仅每步限制", teal, "o")
key(.78, .137, "每步和最终均限制", orange, "D")
label(.04, .055, f"每张静态图片提供 {steps} 步恒定输入。虚线表示由累计参与单元到分类头实际接收的单元，读出后不再发放。", 10, muted)
fig.savefig(folder / "spikes.png")
