"""Check paired readout budgets and plot the final frozen-code experiment."""
import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from refit_heads import ARCHES, HEADS, SOURCES, read, write
from summarize_baselines import means
from plot_baselines import DG, DENSE, INK, MUTED, axes, label, FONT


def summarize(root, seeds):
    records = {}
    for seed in seeds:
        values, effects, stats = {}, {}, {}
        fingerprint = None
        for arch in ARCHES:
            for group in SOURCES:
                name = f"{arch}-{group}"
                path = root/f"seed-{seed}"/name
                meta, m = read(path/"run.json"), read(path/"metrics.json")
                assert meta["seed"]==seed and meta["pair_source"] == group
                assert meta["active_units"] == (205 if arch=="dg" else 2048)
                assert meta["training_source"]=="final_replay" and meta["training_classes"] == [5]*200
                assert meta["source_steps"] == (1550 if group=="base" else 1990)
                assert meta["trainable"] == ["class_weights"] and m["frozen_identical"]
                assert m["evaluation_split"] == "test" and m["count"] == 5794
                check = {k:meta[k] for k in ("encoder_cache","split_sha256","class_order","pairs","epochs",
                        "batch_size","replay_bytes","order_sha256","learning_rate","optimizer","weight_decay")}
                check["descriptor_source"] = meta.get("descriptor_source", "full")
                check["pair_feature"] = meta.get("pair_feature", "cls")
                check["init"] = m["training"]["fresh"]["initial_sha256"]
                if fingerprint is None:
                    fingerprint = check
                assert check == fingerprint and len(meta["pairs"]) == 25
                for mode in ("warm","fresh"):
                    r = m["training"][mode]
                    assert (r["steps"],r["parameters"],r["draws"]) == (640,409600,20000)
                    assert (path/f"{mode}.pt").is_file()
                for mode in HEADS:
                    result = m["results"][mode]
                    row = dict(result["scores"])
                    for kind in ("old_old","old_new"):
                        if kind in result["strata"]:
                            row[kind] = result["strata"][kind]["binary_error"]
                    values[f"{name}-{mode}"] = row
                stats[name] = dict(steps_before=meta["source_steps"], seconds=m["seconds"])
        def contrast(key, a, b):
            effects[key] = {k:values[a][k]-values[b][k] for k in values[a]}
        for arch in ARCHES:
            for group in SOURCES:
                for mode in ("warm","fresh"):
                    key = f"{arch}-{group}-{mode}"
                    contrast(key+"_vs_original",key,f"{arch}-{group}-original")
            for mode in HEADS:
                for group in ("base","G","A","B","C"):
                    contrast(f"{arch}-D_vs_{group}-{mode}",f"{arch}-D-{mode}",f"{arch}-{group}-{mode}")
                for group in ("G", "A", "B", "C"):
                    contrast(f"{arch}-{group}_vs_base-{mode}", f"{arch}-{group}-{mode}", f"{arch}-base-{mode}")
        for group in SOURCES:
            for mode in HEADS:
                contrast(f"dg_vs_dense-{group}-{mode}",f"dg-{group}-{mode}",f"dense-{group}-{mode}")
        records[seed] = dict(scores=values, effects=effects, execution=stats, paired_settings=fingerprint)
    def average(part):
        return {key:means([r[part][key] for r in records.values()]) for key in records[seeds[0]][part]}
    return dict(seeds=seeds, split="test", means=average("scores"), mean_effects=average("effects"),
                descriptor_source=records[seeds[0]]["paired_settings"]["descriptor_source"],
                by_seed=records, budget=dict(parameters=409600, epochs=20, steps=640, draws=20000, replay_bytes=394760000),
                note="Equal-weight seed means. Deltas are after minus before in fractions. Final stage only. "
                     "Forgetting uses each source model's previous ten original stages.")


def plot(root, result):
    fig = Figure(figsize=(13.8,9.0), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    seeds = "、".join(str(s) for s in result["seeds"])
    patch_only = result.get("descriptor_source") == "patch-only"
    source = "仅用空间 patch   /   " if patch_only else ""
    paired_group = "B" if patch_only else "D"
    label(fig,.04,.946,"冻结编码后，重新学习 200 类分类器",20)
    label(fig,.04,.893,f"CUB-200-2011   /   {source}测试集 5,794 张   /   每类回放 5 张   /   种子 {seeds} 等权平均   /   准确率与错误率单位为 %",11,MUTED)
    for x,title in [(.045,"编码来源"),(.19,"分类头"),(.348,"Top-1 ↑"),(.45,"旧类 ↑"),(.545,"新类 ↑"),
                    (.655,"二选一错 ↓"),(.763,"互混 ↓"),(.851,"AUC ↑"),(.929,"遗忘 ↓")]:
        label(fig,x,.822,title,10.7,MUTED,"left" if x<.3 else "center")
    for j,(group,name,color) in enumerate([("dg-base","普通 DG",DG),(f"dg-{paired_group}","二分类 DG",DG),
                                           ("dense-base","普通稠密",DENSE),(f"dense-{paired_group}","二分类稠密",DENSE)]):
        y=.771-.112*j
        if j%2==1:
            fig.add_artist(Rectangle((.035,y-.087),.93,.106,fc="#EBF3F6",ec="none",transform=fig.transFigure,zorder=-1))
        label(fig,.045,y-.034,name,11.7,color)
        for i,(mode,caption) in enumerate(zip(HEADS,["原分类头","继续训练","随机重训"])):
            row=result["means"][f"{group}-{mode}"]
            label(fig,.19,y-.034*i,caption,10.7)
            for x,key in zip([.348,.45,.545,.655,.763,.851,.929],["top1","old","new","binary","confusion","auc","forgetting"]):
                label(fig,x,y-.034*i,f"{100*row[key]:.2f}",11, color if key in ("top1","binary") else INK,"center")
    selection = "随机 3 张竞争图（B）" if patch_only else "最相似的 3 张竞争图（D）"
    label(fig,.045,.318,f"二分类组使用{selection}。继续训练和随机重训均只更新分类头 640 步。遗忘按原先十个阶段的历史最佳准确率计算，单位为百分点。",9.9,MUTED)
    for j,(key,title) in enumerate([("top1","Top-1 变化 ↑"),("binary","二选一错误率变化 ↓")]):
        x=.045+.479*j
        label(fig,x,.256,"二分类 DG 相对普通 DG   /   "+title,12.8)
        nums=[[100*r["effects"][f"dg-{paired_group}_vs_base-{mode}"][key]
               for r in result["by_seed"].values()] for mode in HEADS]
        ax=axes(fig,[x+.106,.095,.284,.123],"x")
        limit=max(.5,np.max(np.abs(nums))*1.13)
        ax.set(xlim=(-limit,limit),ylim=(-.5,2.5))
        ax.axvline(0,color=INK,lw=.9)
        ax.set_yticks([2,1,0],["原分类头","继续训练","随机重训"],fontproperties=FONT)
        for i,vals in enumerate(nums):
            y=2-i
            ax.plot([min(vals),max(vals)],[y,y],color=MUTED,lw=1.5)
            ax.scatter(vals,[y]*len(vals),color="white",edgecolor=MUTED,s=32,zorder=3)
            ax.scatter(np.mean(vals),y,color=DG,marker="D",s=34,zorder=4)
            ax.text(1.03,y,f"{np.mean(vals):+.2f}",va="center",transform=ax.get_yaxis_transform(),color=DG)
    label(fig,.045,.028,"下图比较相同分类头训练方式下的两种编码来源。圆点是逐种子差值，菱形是均值，单位为百分点。",10,MUTED)
    fig.savefig(root/"comparison.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,73])
    args = p.parse_args()
    report = summarize(args.folder,args.seeds)
    write(args.folder/"summary.json", report)
    plot(args.folder, report)
    for key,row in report["means"].items():
        print(key, *(f"{row[k]*100:.2f}" for k in ("top1","old","new","binary","confusion","auc","forgetting")))
