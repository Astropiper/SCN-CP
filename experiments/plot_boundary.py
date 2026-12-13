"""Plot held-out scores, paired changes, and stage diagnostics for DG gradients."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import DENSE, DG, FONT, GRID, INK, MUTED, axes, label

NAMES = {"dg":"标准 DG","near":"临界 DG","random":"随机 DG","dense":"全程稠密",
         "switch":"增量改稠密","dg-fixed":"固定前端 · 标准 DG",
         "near-fixed":"固定前端 · 临界 DG","switch-fixed":"固定前端 · 改稠密"}
BLUE = "#3864A0"
COLORS = {"dg":INK, "near":DG, "dense":DENSE, "random":BLUE}


def overview(root, data):
    fig = Figure(figsize=(13.2,8.1),dpi=145,facecolor="white")
    FigureCanvasAgg(fig)
    label(fig,.04,.947,"临界落选单元的梯度实验",21)
    source = "仅用空间 patch    /    " if data.get("descriptor_source") == "patch-only" else ""
    label(fig,.04,.898,f"CUB 200 类增量回放    /    {source}验证集两折交叉评估    /    每折 25 对易混物种    /    种子 42、73 等权",11,MUTED)
    fields = [("original",k,t) for k,t in [("top1","整体 ↑"),("old","旧类 ↑"),("new","新类 ↑"),
              ("forgetting","遗忘 ↓"),("confusion","互混 ↓"),("binary_error","二选一错 ↓"),("auc","AUC ↑")]]
    fields += [("fresh","binary_error","二选一错 ↓"),("fresh","auc","AUC ↑")]
    xs = np.linspace(.255,.916,9)
    label(fig,.049,.796,"训练组",10,MUTED)
    for i,(h,k,t) in enumerate(fields):
        label(fig,xs[i],.796,t,10,MUTED,"center")
    for lo,hi,title,color in [(0,6,"原分类头",INK),(7,8,"冻结编码后重训头",DENSE)]:
        label(fig,(xs[lo]+xs[hi])/2,.839,title,11,color,"center")
        fig.add_artist(Rectangle((xs[lo]-.038,.818),xs[hi]-xs[lo]+.076,.0025,fc=color))
    for i,(g,n) in enumerate(NAMES.items()):
        y = .751-i*.043-(.015 if i >= 4 else 0)
        fig.add_artist(Rectangle((.037,y-.020),.924,.040,
                       fc="#FCF0E8" if g=="near" else ("#EFF4F7" if i%2==0 else "#FAFBFC")))
        label(fig,.049,y,n,10.6,COLORS.get(g,INK))
        for x,(h,k,t) in zip(xs,fields):
            label(fig,x,y,f'{100*data["means"][g][h][k]:.2f}',10.8,DENSE if h=="fresh" else INK,"center")
    label(fig,.04,.382,"临界 DG 减标准 DG    /    末阶段配对差值（百分点）",13.5)
    for i,(s,color) in enumerate([("种子 42",BLUE),("种子 73",DG),("均值",INK)]):
        label(fig,.72+i*.087,.382,s,10,color)
    for j,(h,k,t) in enumerate([fields[0],fields[5],fields[7],fields[8]]):
        x = .05+j*.236
        label(fig,x,.321,("原头  " if h=="original" else "重训头  ")+t,11)
        vals = [100*data["paired"][s]["near__dg"][h][k] for s in ("42","73")]
        vals.append(np.mean(vals))
        lim = max(.5, max(abs(v) for v in vals))
        ax = axes(fig,[x,.136,.205,.159],"x")
        ax.set(xticks=[],yticks=[],xlim=(-lim*1.62,lim*1.62),ylim=(-.6,2.6))
        ax.axvline(0,color=INK,lw=.8)
        for y,v,c in zip((2,1,0),vals,(BLUE,DG,INK)):
            ax.barh(y,v,height=.5,color=c)
            ax.text(v+(.06 if v>=0 else -.06)*lim,y,f"{v:+.2f}",va="center",
                    ha="left" if v>=0 else "right",color=c,fontsize=10)
    label(fig,.04,.083,"上表除遗忘用百分点外均为 %。下图各面板独立刻度，竖线表示差值为零。",10.3,MUTED)
    label(fig,.04,.048,"最后四行用于定位前端和投影的作用。改用稠密的两组从基础 DG 继续训练，完整稠密对照从基础阶段即使用全部单元。",10.3,MUTED)
    fig.savefig(root/"comparison.png")


def trajectories(root, data):
    fig = Figure(figsize=(13.2,8.9),dpi=145,facecolor="white")
    FigureCanvasAgg(fig)
    label(fig,.04,.95,"增量过程与分层读出",21)
    label(fig,.04,.90,"横轴为已见物种数。阶段曲线使用各阶段原分类头，两个种子等权。",11,MUTED)
    for i,(g,color) in enumerate(COLORS.items()):
        label(fig,.605+.091*i,.90,"● "+NAMES[g],10.5,color)
    for j,(key,caption,start) in enumerate([("top1","全部已见类 Top-1（%）",0),("new","当期新增 10 类 Top-1（%）",1)]):
        x = .07+.49*j
        ax = axes(fig,[x,.575,.393,.225],"y")
        label(fig,x,.838,caption,12)
        for g,color in COLORS.items():
            scores = [[100*v[key] for v in s[g]["stages"][start:]] for s in data["by_seed"].values()]
            ax.plot(np.arange(100+10*start,201,10),np.mean(scores,axis=0),marker="o",
                    lw=2 if g=="near" else 1.5, ms=4, color=color,zorder=10 if g=="near" else 3)
        ax.set_xticks(np.arange(100+10*start,201,10))
    label(fig,.07,.465,"200 类时的原型二选一错误率（%）",12.5)
    label(fig,.56,.465,"重训头的错误率变化（百分点）",12.5)
    ax = axes(fig,[.07,.155,.39,.245],"y")
    for g,color in COLORS.items():
        vals=[data["means"][g]["diag"][k+"_binary_error"]*100 for k in ("fused","response","code")]
        ax.plot(range(3),vals,marker="o",lw=2,ms=5,color=color)
    ax.set_xticks(range(3),["融合特征","Softplus 后","最终编码"],fontproperties=FONT)
    ax.set_xlim(-.18,2.19)
    ax = axes(fig,[.56,.155,.39,.245],"y")
    ax.axhline(0,color=MUTED,lw=1)
    all_deltas = [0.]
    for i,(name,c) in enumerate([("near__dg",DG),("near-fixed__dg-fixed",DENSE)]):
        values = [100*d[name]["fresh"]["binary_error"] for d in data["paired"].values()]
        values.append(np.mean(values))
        all_deltas.extend(values)
        x = np.arange(3)+(.18 if i else -.18)
        ax.bar(x,values,.31,color=c)
        for xx,v in zip(x,values):
            ax.text(xx,v+(.08 if v>=0 else -.08),f"{v:+.2f}",ha="center",
                    va="top" if v<0 else "bottom",fontsize=10,color=c)
    ax.set_xticks(range(3),["种子 42","种子 73","均值"],fontproperties=FONT)
    padding = max(.3, .2*(max(all_deltas)-min(all_deltas)))
    ax.set_ylim(min(all_deltas)-padding, max(all_deltas)+padding)
    label(fig,.564,.426,"● 更新前端",10,DG)
    label(fig,.671,.426,"● 冻结前端",10,DENSE)
    label(fig,.07,.065,"各层用每类 5 张回放图构建余弦原型。",10.5,MUTED)
    label(fig,.56,.065,"各自用临界 DG 减标准 DG，负值表示误判减少。",10.5,MUTED)
    fig.savefig(root/"diagnostics.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root = parser.parse_args().folder
    data = json.loads((root/"summary.json").read_text())
    overview(root, data)
    trajectories(root, data)
