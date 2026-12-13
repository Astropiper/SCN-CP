"""Paired comparisons of frozen DG projections under a common readout protocol."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import DENSE, DG, INK, MUTED, axes, label
from summarize_constrained import difference, mean_rows, read, write


NAMES = {
    "source":"原模型", "margin_direct":"错图＋低分差，未续训",
    "head":"只均衡续训分类头", "random_binary":"随机二分类＋续训",
    "near_binary":"近邻二分类＋续训", "errors":"仅错图＋续训",
    "margin":"错图＋低分差＋续训", "all":"三项全开＋续训",
    "margin_warm":"低分差，保留更新的头续训",
}
COMPARISONS = [("head", "source"), ("margin_direct", "source"), ("margin", "margin_direct"),
               ("margin", "random_binary"), ("margin", "errors"), ("all", "margin"),
               ("margin_warm", "margin")] + [(a, "head") for a in list(NAMES)[3:]]


def collect(folder):
    rows = {}
    for path in sorted(folder.glob("seed-*/metrics.json"), key=lambda p:int(p.parent.name[5:])):
        seed = int(path.parent.name[5:])
        scores = read(path)
        info = read(path.parent/"run.json")
        assert seed == info["seed"] and info["epochs"] == 20
        rows[seed] = {}
        for split, values in scores.items():
            assert set(values) == set(NAMES)
            effects = {a+"_vs_"+b:difference(values[a], values[b]) for a,b in COMPARISONS}
            rows[seed][split] = dict(scores=values, effects=effects)
        rows[seed]["budget"] = {k:{phase:{m:r[m] for m in ("parameters","steps","draws")}
                                for phase,r in v.items()} for k,v in info["training"].items()}
    cohorts = {}
    for name, seeds in (("all", list(rows)), ("previous", [s for s in rows if s in (42,73)]),
                        ("new", [s for s in rows if s not in (42,73)])):
        if not seeds:
            continue
        result = {"seeds":seeds, "target_seeds":[s for s in seeds if
                  "target_binary_error" in rows[s]["test"]["scores"]["source"]]}
        for split in ("test", "validation"):
            result[split] = {}
            for field in ("scores", "effects"):
                result[split][field] = {k:mean_rows([rows[s][split][field][k] for s in seeds])
                                        for k in rows[seeds[0]][split][field]}
        cohorts[name] = result
    return dict(by_seed=rows, cohorts=cohorts)


def plot(folder, data):
    cohort = data["cohorts"]["all"]
    seeds = cohort["seeds"]
    fig = Figure(figsize=(12.4, 8.7), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .04, .95, "均衡续训分类头后，不同分组方式的表现", 19)
    label(fig, .04, .902, f"CUB 200 类   /   {len(seeds)} 个种子等权平均   /   测试集 5,794 张   /   每类回放 5 张，冻结编码，分类头更新 640 步", 11, MUTED)
    columns = [("top1","Top-1 ↑"), ("old","旧类 ↑"), ("new","新类 ↑"), ("binary_error","二选一错误 ↓"),
               ("auc","种对 AUC ↑"), ("confusion","互混 ↓"), ("forgetting","遗忘 ↓")]
    xs = np.linspace(.312,.923,len(columns))
    label(fig, .05, .837, "训练方案", 11, MUTED)
    for x, (_, title) in zip(xs, columns):
        label(fig, x, .837, title, 10, MUTED, "center")
    for i,(arm,title) in enumerate(NAMES.items()):
        y = .790 - .043*i
        color = {"head":INK,"random_binary":DG,"margin":DENSE}.get(arm,MUTED)
        if i%2 == 0:
            fig.add_artist(Rectangle((.04,y-.021),.926,.042,transform=fig.transFigure,fc="#EFF5F8",ec="none"))
        label(fig,.05,y,title,10.5,color)
        for x,(key,_) in zip(xs,columns):
            label(fig,x,y,f'{100*cohort["test"]["scores"][arm][key]:.2f}',11,color,"center")
    label(fig,.04,.392,"二选一错误、种对 AUC 和互混按验证集固定的 25 对计算。遗忘用百分点表示，其余列用 %。",10,MUTED)
    for offset,metric,title in [(0,"top1","Top-1 差值 ↑"),(.488,"binary_error","二选一错误率差值 ↓")]:
        label(fig,.04+offset,.322,title+"   /   相对只续训分类头，百分点",11.5)
        ax = axes(fig,[.078+offset,.099,.385,.18],"x")
        arr = np.arange(len(seeds))
        for arm,dy,color in (("random_binary",-.18,DG),("margin",.18,DENSE)):
            vals = [100*data["by_seed"][s]["test"]["effects"][arm+"_vs_head"][metric] for s in seeds]
            ax.barh(arr+dy,vals,height=.30,color=color)
        ax.set_yticks(arr,labels=[str(s) for s in seeds])
        ax.invert_yaxis()
        ax.axvline(0,color=MUTED,lw=.9)
    label(fig,.04,.034,"橙色    随机二分类＋续训",10.5,DG)
    label(fig,.29,.034,"绿色    错图＋低分差＋续训",10.5,DENSE)
    label(fig,.585,.034,"每个种子使用相同的初始分类头和回放顺序。",10,MUTED)
    fig.savefig(folder/"comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    data = collect(args.folder)
    write(args.folder/"summary.json",data)
    plot(args.folder,data)
