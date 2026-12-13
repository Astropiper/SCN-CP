"""Draw the paired test-set differences from summarize_correction.py output."""
import json
import math
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

folder = Path(sys.argv[1])
data = json.loads((folder / "summary.json").read_text())
seeds = data["seeds"]
if len(seeds) != 2:
    raise ValueError("This figure compares exactly two seeds.")
font = Path("/System/Library/Fonts/STHeiti Light.ttc")
zh = FontProperties(fname=str(font)) if font.exists() else FontProperties(family="sans-serif")
ink, muted, line = "#122d43", "#516a7c", "#dbe5eb"
blue, orange = "#087c86", "#bb562d"
groups = [("dg-projection", "DG 仅投影层"), ("dg-all", "DG 全部可训练层"), ("dense-projection", "稠密 仅投影层"),
          ("dense-all", "稠密 全部可训练层")]
rows = []
for g, label in groups:
    arch, scope = g.split("-")
    rows.append((g, arch + "-ce", label, "与原基线比较"))
    rows.append((g, arch + "-random-" + scope, label, "与等步数随机组比较"))
fields = [("binary_error", "二选一错误率变化"), ("confusion", "200 类互混率变化")]

def diffs(g, ref, key):
    results = [data["by_seed"][str(seed)]["groups"] for seed in seeds]
    return [(r[g][key] - r[ref][key]) * 100 for r in results]

limit = max(abs(x) for k, _ in fields for g, ref, *_ in rows for x in diffs(g, ref, k))
limit = max(1, math.ceil(limit * 2) / 2)
fig = Figure(figsize=(12.5, 7.9), dpi=150, facecolor="white")
FigureCanvasAgg(fig)
def label(x,y,text,size=11,color=ink,**kw):
    fig.text(x,y,text,fontproperties=zh,fontsize=size,color=color,va="center",**kw)

label(.047,.931,"错分纠正后，易混鸟种的测试错误率如何变化？",21)
label(.047,.864,"各点表示纠错组减去对应对照组，单位为百分点。负值表示错误减少，右列为两种子的均值。",11.5,muted)
for n, color in enumerate((blue,orange)):
    x = .784 + .098*n
    fig.add_artist(Line2D([x],[.932],color=color,marker=("o","D")[n],markersize=6,ls="",transform=fig.transFigure))
    label(x+.013,.931,f"种子 {seeds[n]}",11,ink)
bottom, height = .17, .565
def pos(j):
    return bottom+height*(1-(j+.5)/len(rows))
for j, (_, _, title, ref) in enumerate(rows):
    if j%2==0:
        label(.046,pos(j)-height/(2*len(rows)),title,12)
    label(.193,pos(j),ref,10,muted)
for y in [bottom+height*i/len(groups) for i in range(len(groups)+1)]:
    fig.add_artist(Line2D([.046,.956],[y,y],color=line,linewidth=.8,transform=fig.transFigure,zorder=0))
for col, (key, title) in enumerate(fields):
    left = .36+col*.325
    width = .223
    ax = fig.add_axes([left,bottom,width,height],facecolor="none")
    label(left+width/2,.774,title,13,ha="center")
    label(left+width+.035,.774,"均值",10,muted,ha="center")
    ax.set(xlim=(-limit*1.08,limit*1.08),ylim=(len(rows)-.5,-.5),yticks=[])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(1 if limit>1.5 else .5))
    ax.tick_params(axis="x",labelsize=9,colors=muted,length=0,pad=7)
    ax.grid(axis="x",color="#e9eff3",linewidth=.6)
    ax.axvline(0,color="#6a828e",lw=1.2)
    for i,(g,ref,*_) in enumerate(rows):
        vals = diffs(g,ref,key)
        ax.plot(vals,[i-.06,i+.06],lw=1.6,color="#9cafbb",zorder=3)
        for n,v in enumerate(vals):
            ax.scatter([v],[i+(-.06,.06)[n]],s=58,marker=("o","D")[n],color=(blue,orange)[n],
                       edgecolor="white",linewidth=.9,zorder=4)
        fig.text(left+width+.035,pos(i),f"{sum(vals)/2:+.2f}",ha="center",va="center",
                 fontsize=11,color=ink,fontweight="normal")
label(.046,.068,"CUB-200-2011   /   官方测试集 5,794 张图   /   每个种子用验证集 CLS 预选 25 对，组内固定。随机组逐批匹配额外更新时点与新旧类抽样量。",10,muted)
fig.savefig(folder / "comparison.png",dpi=150)
