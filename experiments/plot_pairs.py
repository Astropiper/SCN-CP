"""Comparison charts for cumulative tests and matched validation interventions."""
from pathlib import Path
import argparse
import json

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from plot_baselines import DG, DENSE, INK, MUTED, FONT, label, axes


NAMES = {"base": "普通训练", "A": "随机 3  ·  仅投影", "B": "随机 3  ·  联合",
         "C": "最近 1  ·  联合", "D": "最近 3  ·  联合", "E": "最近 3  ·  联合",
         "F": "最近 3  ·  仅分类头", "G": "最近 3  ·  联合"}
LOSSES = {"base": "—", **dict.fromkeys("ABCD", "二分类"), "E": "二分类 + CE",
          "F": "二分类 + CE", "G": "仅 CE"}
ARCHES = [("dg", "DG", DG), ("dense", "稠密", DENSE)]


def figure(title, caption, height=9.):
    fig = Figure(figsize=(13.6, height), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .04, .95, title, 20)
    label(fig, .04, .903, caption, 11, MUTED)
    return fig


def band(fig, y, height, color):
    fig.add_artist(Rectangle((.035, y-height/2), .93, height, transform=fig.transFigure,
                             fc=color, ec="none", zorder=-1))


def effects_panel(fig, left, title, names, items, color, limits, y=.098, height=.23):
    label(fig, left, y+height+.04, title, 13.3)
    ax = axes(fig, [left+.15, y, .242, height], "x")
    ax.set(xlim=(-limits, limits), ylim=(-.5, len(names)-.5))
    ax.axvline(0, color=INK, lw=.95)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    ax.set_yticks(range(len(names)-1, -1, -1), names, fontproperties=FONT, fontsize=10)
    for i, values in enumerate(items):
        row = len(names)-i-1
        avg = np.mean(values)
        ax.plot([min(values), max(values)], [row]*2, lw=1.8, color="#9EB1BC")
        for j, value in enumerate(values):
            ax.scatter(value, row, s=35, color="white", edgecolor=MUTED,
                       marker=["o","s"][j%2], zorder=3)
        ax.scatter(avg, row, s=35, color=color, marker="D", zorder=4)
        ax.text(1.04, row, f"{avg:+.2f}", color=color, va="center", transform=ax.get_yaxis_transform())


def plot(folder, data):
    seeds = "、".join(map(str, data["seeds"]))
    source = "仅用空间 patch   ·   " if data.get("descriptor_source") == "patch-only" else ""
    fig = figure("错分图片配对训练   /   在易混物种上有多少收益？",
                 f"CUB-200-2011   ·   {source}官方测试集 5,794 张   ·   种子 {seeds} 等权平均   ·   每种子固定 25 对易混种   ·   下表单位为 %", 9.8)
    for x, name in [(.046, "组别"), (.101, "配对与更新范围"), (.265, "追加损失")]:
        label(fig, x, .807, name, 10.5, MUTED)
    metrics = [("top1", "Top-1 ↑"), ("binary", "二选一错 ↓"), ("confusion", "互混 ↓"), ("auc", "AUC ↑")]
    for j, (_, name, color) in enumerate(ARCHES):
        label(fig, .51+.302*j, .844, name, 13, color, "center")
        for i, (_, text) in enumerate(metrics):
            label(fig, .40+.074*i+.302*j, .807, text, 10, MUTED, "center")
    for i, key in enumerate(NAMES):
        y = .761-.043*i
        if key in ("D", "E") or not i%2:
            band(fig, y, .043, "#E9F3F4" if key in ("D", "E") else "#F3F6F8")
        label(fig, .046, y, key if key != "base" else "基线", 11.4)
        label(fig, .101, y, NAMES[key], 11)
        label(fig, .265, y, LOSSES[key], 10.5)
        for j, (arch, _, color) in enumerate(ARCHES):
            row = data["means"][arch+"-"+key]
            for k, (field, _) in enumerate(metrics):
                label(fig, .40+.074*k+.302*j, y, f"{100*row[field]:.2f}", 11.2,
                      color if field == "binary" else INK, "center")
    label(fig, .043, .411, "联合指同步更新投影层与分类头。CE 为全部已见类交叉熵。各组追加 440 步，C 组每次只抽取一张竞争图。", 10, MUTED)
    names = ["解冻分类头   B − A", "最近与随机   D − B", "三张与一张   D − C", "加入 CE   E − D",
             "加投影更新   E − F", "加二分类   E − G"]
    contrasts = ["unfreeze", "nearest_vs_random", "k3_vs_k1", "add_ce", "add_projection", "add_binary"]
    values = [[[100*r["effects"][a+"-"+k]["binary"] for r in data["by_seed"].values()]
               for k in contrasts] for a, _, _ in ARCHES]
    limits = max(.5, np.max(np.abs(values))*1.10)
    for j, (_, name, color) in enumerate(ARCHES):
        effects_panel(fig, .042+j*.475, name+"   /   二选一错误率变化（百分点）", names, values[j], color, limits)
    label(fig, .044, .032, "负值表示错误率降低。圆点和方点依次对应种子 "+seeds+"，菱形与右侧数值为均值。各组独立记录自身错图。", 10, MUTED)
    fig.savefig(folder/"comparison.png")
    stages(folder, data)
    breakdown(folder, data)


def stages(folder, data):
    fig = figure("逐阶段准确率   /   最近三张配对的两种训练目标",
                 "各阶段按所有已见类预测。带圆点的实线为纯二分类 D，虚线为二分类加全类别交叉熵 E，灰线为不追加训练的基线。", 8.1)
    for i, (arch, name, color) in enumerate(ARCHES):
        for j, (metric, caption) in enumerate([("top1", "全部已见类"), ("old", "旧类"), ("new", "新类")]):
            x = .072+.317*j
            y = .54-.393*i
            label(fig, x, y+.29, name+"   /   "+caption+" Top-1（%）", 12, color)
            ax = axes(fig, [x, y, .257, .247], "y")
            for key, style, c in [("base", "-", "#9EADB6"), ("D", "-", color), ("E", "--", color)]:
                rows = [r["stages"][arch+"-"+key] for r in data["by_seed"].values()]
                start = int(metric == "old" or metric == "new")
                counts = [s["seen"] for s in rows[0][start:]]
                mean = np.mean([[s[metric] for s in row[start:]] for row in rows], axis=0)
                ax.plot(counts, 100*mean, color=c, ls=style, marker="o" if key == "D" else None, ms=3)
            ax.set_xticks(counts[::2])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if i:
                ax.set_xlabel("已见类别数", fontproperties=FONT, color=MUTED)
    label(fig,.043,.032,"各点按种子等权平均。新旧类从第一次增量开始统计，纵轴按各图数据范围绘制。",10,MUTED)
    fig.savefig(folder/"stages.png")


def breakdown(folder, data):
    """Decompose pair error at the original equal pair weights, not equal stratum weights."""
    records = list(data["by_seed"].values())
    if any(not {"old_new", "old_old"} <= r["strata"]["dg-base"].keys() for r in records):
        return
    fig = figure("DG 用最相似的三张图片做二分类   /   收益来自哪些种对？",
                 "官方测试集   ·   D 组与原 DG 基线比较   ·   末阶段 190 个旧类、10 个新类   ·   每个种子按 25 对物种等权计算", 7.8)
    changes = {k:np.mean([r["strata"]["dg-base"][k]["contribution"] -
                           r["strata"]["dg-D"][k]["contribution"] for r in records])*100
               for k in ("old_new", "old_old")}
    total = -100*data["mean_effects"]["dg-D_vs_base"]["binary"]
    for j, (caption, value, color) in enumerate([("全部种对", total, INK), ("一旧一新", changes["old_new"], DENSE),
                                                ("两个旧类", changes["old_old"], DG)]):
        x = .045+.309*j
        label(fig, x, .813, caption+"的二选一错误率降幅贡献", 11, MUTED)
        label(fig, x, .742, f"{value:.2f} 个百分点", 21, color)
    def number(x, y, val, color=INK):
        label(fig, x, y, f"{100*val:.2f}", 11, color, "center")
    cols = [(.05,"种子"),(.132,"类别关系"),(.28,"种对数"),(.408,"基线错误率"),(.55,"D 组错误率"),
            (.697,"错误率变化"),(.857,"种对 AUC 变化")]
    for i,(x, caption) in enumerate(cols):
        label(fig,x,.636,caption,10.5,MUTED,"left" if i<2 else "center")
    for j,(seed, record) in enumerate(data["by_seed"].items()):
        for k, (kind, text) in enumerate([("old_new", "一旧一新"), ("old_old","两个旧类")]):
            y = .578-.056*(2*j+k)
            if k == 0:
                band(fig,y,.055,"#EAF4F2")
            b, d = [record["strata"][key][kind] for key in ("dg-base","dg-D")]
            label(fig,.05,y,str(seed),11)
            label(fig,.132,y,text,11)
            label(fig,.28,y,str(b["count"]),11,INK,"center")
            number(.408, y, b["binary_error"])
            number(.55, y, d["binary_error"])
            for x, metric in [(.697,"binary_error"),(.857,"auc")]:
                label(fig,x,y,f'{(d[metric]-b[metric])*100:+.2f}',11,INK,"center")
    label(fig,.045,.339,"一旧一新种对中，两种误判方向的变化",13.5)
    for i, (metric, caption) in enumerate([("old_to_new","旧类误判为新类"), ("new_to_old","新类误判为旧类")]):
        x = .045+.467*i
        label(fig,x,.284,caption+"（%）",11,MUTED)
        ax = axes(fig,[x+.081,.126,.29,.123],"x")
        ax.set(xlim=(-3,103),ylim=(-.55,len(records)-.45))
        ax.set_yticks(range(len(records)-1,-1,-1), [f"种子 {v}" for v in data["seeds"]],fontproperties=FONT)
        for j, record in enumerate(records):
            vals = [100*record["strata"][key]["old_new"][metric] for key in ("dg-base","dg-D")]
            y = len(records)-1-j
            ax.plot(vals, [y,y], lw=2, color="#9AB0B7")
            ax.scatter([vals[0]], [y], s=45, facecolor="white", edgecolor=MUTED, zorder=4)
            ax.scatter([vals[1]], [y], s=33, color=DENSE, marker="D", zorder=5)
            ax.text(1.025, y, f"{vals[0]:.1f} → {vals[1]:.1f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=10, color=INK)
    label(fig,.045,.034,"空心圆为基线，菱形为 D 组。表中错误率用 %，变化用百分点。上方贡献保留每对 1/25 的权重，再对种子等权平均。",10,MUTED)
    fig.savefig(folder/"pair_breakdown.png")


def validation(folder):
    target = folder/"validation-controls"
    data = json.loads((target/"summary.json").read_text())
    fig = figure("固定同一批错图   /   单次区分训练的即时效果",
                 "仅在验证集评估。每个阶段从相同普通训练权重分支，各做 40 步，评估后丢弃分支。每项先在 11 个阶段取均值，再平均两个种子。", 8.7)
    names = ["混合损失 · 解冻分类头", "混合损失 · 最近替代随机", "二分类 · 解冻分类头", "二分类 · 最近替代随机",
             "联合更新相对仅分类头", "混合损失相对仅 CE", "混合损失相对仅二分类", "最近三张相对最近一张"]
    keys = ["unfreeze_mixed", "nearest_mixed", "unfreeze_binary", "nearest_binary",
            "add_projection", "add_binary", "add_ce", "k3_vs_k1"]
    for row,(metric, title) in enumerate([("binary", "二选一错误率变化 ↓"), ("top1","整体 Top-1 变化 ↑")]):
        values = [[[100*s[k][metric] for s in data[a]["by_seed"].values()] for k in keys] for a,_,_ in ARCHES]
        limit = max(.1, np.max(np.abs(values))*1.1)
        for j, (_, name, color) in enumerate(ARCHES):
            effects_panel(fig, .042+j*.475, name+"   /   "+title, names, values[j], color,
                          limit, y=.528-row*.435, height=.282)
    label(fig,.043,.028,"单位为百分点。圆点和方点依次对应种子 "+"、".join(map(str,data["seeds"]))+"，菱形为均值。各阶段验证图有重复，不能视为独立样本。",10,MUTED)
    fig.savefig(target/"comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if (args.folder/"summary.json").exists():
        plot(args.folder, json.loads((args.folder/"summary.json").read_text()))
    if (args.folder/"validation-controls/summary.json").exists():
        validation(args.folder)
