"""Paired summary for the population-training and completion experiments."""
import json
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

folder = Path(sys.argv[1])
summary = json.loads((folder / "summary.json").read_text())
means = summary["means"]
patch_only = summary.get("descriptor_source") == "patch-only"
ink, slate, grid = "#152f43", "#506a7c", "#dce6ee"
teal, copper = "#007e79", "#b45420"
path = Path("/System/Library/Fonts/STHeiti Light.ttc")
font = FontProperties(fname=str(path)) if path.is_file() else FontProperties(family="sans-serif")
fig = Figure(figsize=(12.3, 6.5), dpi=155, facecolor="white")
FigureCanvasAgg(fig)


def label(x, y, text, size=11, color=ink, align="left"):
    fig.text(x,y,text,fontproperties=font,fontsize=size,va="center",ha=align,color=color)


def frame(left, title, subtitle, lo, hi, ticks):
    label(left, .746, title, 15)
    label(left, .69, subtitle, 10, slate)
    ax = fig.add_axes([left+.117,.247,.294,.381])
    ax.set(xlim=(lo,hi),ylim=(-.55,3.55),xticks=ticks,yticks=[])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",color=grid,linewidth=.75)
    ax.tick_params(axis="x",length=0,colors=slate,labelsize=10,pad=6)
    return ax


def key(left, y, text, color, marker):
    fig.add_artist(Line2D([left],[y],ls="",marker=marker,markersize=6,color=color,transform=fig.transFigure))
    label(left+.013,y,text,10,slate)


label(.045,.925,"两阶段训练的效果" if patch_only else "两阶段训练与记忆补全的效果",22)
source = "DINOv2 空间 patch" if patch_only else "DINOv2 ViT-B/14"
label(.045,.851,f"CUB-200-2011     /     {source}     /     种子 42 和 73 的测试集均值",11,slate)
fig.add_artist(Line2D([.045,.952],[.807,.807],lw=1,color=grid,transform=fig.transFigure))
left=.045
names=["原基线","两阶段交叉熵","加低频惩罚","再加重入奖励"]


def variants(left, metric, title, subtitle):
    modes = ("baseline", "ce", "rare", "group")
    scores = np.array([[100 * means[f"{g}-{mode}"][metric] for g in ("dg","dense")] for mode in modes])
    lo, hi = scores.min(), scores.max()
    pad = max(.5, .2 * (hi - lo))
    a = frame(left, title, subtitle, lo - pad, hi + pad, np.linspace(lo-.15*pad, hi+.15*pad, 4).round(1))
    for i, values in enumerate(scores):
        y = 3-i
        a.plot(values,[y,y],color="#abbec9",lw=2,zorder=2)
        a.text(-.065,y,names[i],transform=a.get_yaxis_transform(),fontproperties=font,
               ha="right",va="center",color=ink,fontsize=10.5)
        for x,y_offset,c,marker in zip(values,[.22,-.22],[teal,copper],["o","D"]):
            a.scatter([x],[y],color=c,s=55,marker=marker,edgecolor="white",zorder=3)
            a.text(x,y+y_offset,f"{x:.2f}",ha="center",va="center",color=c,fontsize=10)


variants(left,"binary","易混种二选一错误率（%）","每个种子用验证集预选 25 对。数值越低越好。")
key(.18,.152,"DG",teal,"o")
key(.27,.152,"无 DG（稠密）",copper,"D")
right=.527
b_subtitle = "全部 5,794 张官方测试图。数值越高越好。"
if patch_only:
    variants(right,"top1","200 类 Top-1（%）",b_subtitle)
    label(.045,.064,"每组先做固定 10 轮普通训练。区别训练最多 10 轮，按验证集选择轮次。",10,slate)
    fig.savefig(folder/"population.png")
    sys.exit(0)

completion = json.loads((folder / "dg-rare-completion.json").read_text())["means"]
b=frame(right,"DG 加低频惩罚后的 200 类 Top-1（%）","同一批鸟喙可见的测试图片。数值越高越好。",53,71,[54,58,62,66,70])
for i,(method,title) in enumerate(zip(("direct","nearest","ca3","ca3_ca1"),
                                      ("直接分类","最近邻混合","CA3","CA3 + CA1"))):
    y=3-i
    values=[completion[case][method]["top1"]*100 for case in ("beak","matched_clean")]
    b.plot(values,[y,y],color="#abbec9",lw=2,zorder=2)
    b.text(-.065,y,title,transform=b.get_yaxis_transform(),fontproperties=font,
           ha="right",va="center",color=ink,fontsize=10.5)
    for x,side,c,marker in zip(values,[-1,1],[copper,teal],["D","o"]):
        b.scatter([x],[y],color=c,s=55,marker=marker,edgecolor="white",zorder=3)
        b.text(x+side*.4,y,f"{x:.2f}",ha="left" if side>0 else "right",va="center",color=c,fontsize=10)
key(.674,.152,"遮挡鸟喙",copper,"D")
key(.797,.152,"原图",teal,"o")
label(.045,.064,"区别训练最多 10 轮，每轮重算同种支持率。右图两种子分别有 815 和 792 张配对图片，检索均使用相同的 1,000 条训练记忆。",10,slate)
fig.savefig(folder/"population.png")
