"""Matched post-training comparisons against each architecture's historical warm head."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import DENSE, DG, INK, MUTED, axes, label
from refit_heads import digest, schedule
from stack_readout import ARCHES, load, read, write
from summarize_constrained import difference, mean_rows

PREVIOUS, NEW = (42,73), (401,509)
SPLITS = ("validation", "test")
SHORT = {"margin":"margin5", "errors":"errors5", "random_correct":"random5"}


def check(root, seed, arch, variant):
    rel = Path(variant)/f"seed-{seed}"/arch
    folder = root/"heads"/rel
    info = read(folder/"run.json")
    source = Path(info["source"])
    run = read(source/"run.json")
    base = read(source/"metrics.json")
    assert sha256((source/"model.pt").read_bytes()).hexdigest() == info["source_sha256"]
    assert (info["seed"],info["arch"],info["noise"]) == (seed,arch,variant=="noise")
    assert (info["main_steps"],info["pair_steps"],info["replay_bytes"]) == (1550,440,394760000)
    assert info["threads"]==3 and info["class_order"]==run["class_order"]
    assert info["split_sha256"]==run["split_sha256"]
    assert len(base["stages"])==11 and np.all(np.bincount(info["replay_labels"],minlength=200)==5)
    pairs = [r["class_ids"] for r in base["separation"]["pairs"]]
    assert len(pairs)==25
    common = dict(pairs=pairs,class_order=info["class_order"],labels=info["replay_labels"],
                  split=info["split_sha256"],encoder_cache=run["encoder_cache"])
    original = load(source/"model.pt")["model_state_dict"]
    raw = {split:{} for split in SPLITS}
    budgets = {}
    confirm = variant=="noise" and seed in NEW
    if confirm:
        assert set(info["training"])=={"head5","head20"}
    for group in (("heads",) if confirm else ("heads","short","prototypes")):
        path = root/group/rel
        meta, report = read(path/"run.json"), read(path/"metrics.json")
        assert report["pairs"] == pairs
        if group=="short":
            assert info["groups"]==meta["groups"] and info["source_sha256"]==meta["source_sha256"]
        for name,rec in meta["training"].items():
            key = SHORT[name] if group=="short" else name
            ck = load(path/f"{name}.pt")
            weights = ck["model_state_dict"]
            assert ck["class_order"]==common["class_order"] and ck["encoder_cache"]==run["encoder_cache"]
            assert digest(weights["class_weights"].numpy())==rec["head"]["final_sha256"]
            ref = original
            if group=="prototypes":
                ref = load(folder/(rec["source"]+".pt"))["model_state_dict"]
                budgets[key] = dict(budgets[rec["source"]])
                if name=="prototype":
                    budgets[key] = dict(head_steps=0,head_draws=0,extra_steps=0,extra_draws=0,extra_parameters=0)
            else:
                head, phase = rec["head"],rec["phase"]
                epochs = len(head["history"])
                assert rec["order_sha256"]==digest(schedule(seed,1000,epochs))
                assert (head["parameters"],head["steps"],head["draws"])==(409600,32*epochs,1000*epochs)
                assert head["initial_sha256"]==digest(original["class_weights"].numpy())
                if group=="short":
                    ref = load(folder/(name+".pt"))["model_state_dict"]
                    assert phase==info["training"][name]["phase"]
                    assert head["history"]==info["training"][name]["head"]["history"][:5]
                budgets[key] = dict(head_steps=head["steps"],head_draws=head["draws"],extra_steps=phase["steps"],
                                    extra_draws=phase["draws"],extra_parameters=phase["parameters"])
            for k,v in weights.items():
                if k=="class_weights" or (group=="heads" and not name.startswith("head") and k.startswith("dg_projection.")):
                    continue
                assert torch.equal(v,ref[k])
        for split in SPLITS:
            for name,row in report[split].items():
                if name=="original" and group!="heads":
                    assert raw[split]["original"]==row["scores"]
                    continue
                key = SHORT[name] if group=="short" and name!="original" else name
                assert sum(row["hits"]) == round(row["scores"]["top1"]*(5794 if split=="test" else 1200))
                raw[split][key] = row["scores"]
    assert raw["test"]["original"]["top1"]==base["final_accuracy"]
    args = {k:v for k,v in run["arguments"].items() if k not in ("cache","output","command","patch_noise_std")}
    record = dict(source=str(source),sha256=info["source_sha256"],budget=budgets,
                  error_groups=sum(g["error"] for g in info["groups"]),
                  margin_groups=sum(not g["error"] for g in info["groups"]),
                  stages=[s["accuracy"] for s in base["stages"]], scores=raw)
    return common,args,record


def aggregate(records, seeds):
    result = dict(seeds=list(seeds))
    for split in SPLITS:
        result[split] = {}
        for field in ("scores","deltas"):
            rows = [records[s][field][split] for s in seeds]
            # Patch-noise experiments only cover the historical seeds.
            result[split][field] = {k:mean_rows([row[k] for row in rows])
                                    for k in rows[0] if all(k in row for row in rows)}
    return result


def collect(root, arches, seeds, noisy, confirm=False):
    result = {}
    keys = {}
    for arch in arches:
        records = {}
        for seed in seeds:
            common,settings,rec = check(root,seed,arch,"clean")
            assert common==keys.setdefault(seed,common)
            if noisy and (seed in PREVIOUS or (confirm and arch=="dense-G")):
                control,args,noise = check(root,seed,arch,"noise")
                assert control==common and args==settings
                rec["noise"] = {k:v for k,v in noise.items() if k!="scores"}
                for split in SPLITS:
                    rec["scores"][split].update({"noise_"+k:v for k,v in noise["scores"][split].items()})
            rec["deltas"] = {}
            for split in SPLITS:
                scores = rec["scores"][split]
                delta = {k:difference(v,scores["head20"]) for k,v in scores.items()}
                for a,b in (("margin5","head5"),("margin5","errors5"),("margin5","random5"),
                            ("margin","errors"),("margin","random_correct"),("margin5","margin")):
                    delta[a+"_vs_"+b] = difference(scores[a],scores[b])
                if "noise_head20" in scores:
                    for name in ("head5","head20","margin","margin5","original"):
                        if "noise_"+name not in scores:
                            continue
                        delta["noise_vs_clean_"+name] = difference(scores["noise_"+name],scores[name])
                    delta["noise5_vs_noise20"] = difference(scores["noise_head5"],scores["noise_head20"])
                rec["deltas"][split] = delta
            records[seed] = rec
        cohorts = {}
        for name,subset in (("previous",PREVIOUS),("new",NEW),("all",seeds)):
            ids = [s for s in subset if s in records]
            if ids:
                cohorts[name] = aggregate(records, ids)
        result[arch] = dict(by_seed=records, cohorts=cohorts)
    return result


def plot(root, data, group, filename):
    first = next(iter(data.values()))["cohorts"][group]
    seeds = first["seeds"]
    fig = Figure(figsize=(13,9),dpi=140,facecolor="white")
    FigureCanvasAgg(fig)
    label(fig,.04,.949,"在历史最佳增量模型上追加训练，收益有多大？",19)
    label(fig,.041,.9,"CUB 200 类  /  官方测试集 5,794 张  /  仅用空间 patch  /  每类回放 5 张  /  种子 "+"、".join(map(str,seeds))+" 等权平均",11,MUTED)
    columns = [("top1","Top-1 ↑"),("old","旧类 ↑"),("new","新类 ↑"),("binary_error","二选一错 ↓"),
               ("auc","种对 AUC ↑"),("confusion","互混 ↓"),("forgetting","遗忘 ↓")]
    xs = np.linspace(.328,.927,len(columns))
    label(fig,.045,.839,"每阶段配对",10.5,MUTED)
    label(fig,.159,.839,"末阶段追加方案",10.5,MUTED)
    for x,(_,name) in zip(xs,columns):
        label(fig,x,.839,name,10,MUTED,"center")
    candidates = {a:("noise_head20" if "noise_head20" in row["cohorts"][group]["test"]["scores"]
                     else "head5") for a,row in data.items()}
    for i,(arch,result) in enumerate(data.items()):
        candidate = candidates[arch]
        options = [("head20","原方案，20 轮"),("head5","缩短到 5 轮"),("margin","低分差＋20 轮"),
                   ("margin5","低分差＋5 轮")]
        if "noise_head5" in result["cohorts"][group]["test"]["scores"]:
            options.extend([("noise_head20","常规加噪＋20 轮"),("noise_head5","常规加噪＋5 轮")])
        else:
            options.extend([("random5","随机判对图＋5 轮"),("fused","原型融合＋20 轮")])
        y = .79-.211*i
        color = DG if arch=="dg-A" else DENSE
        fig.add_artist(Rectangle((.036,y-.18),.934,.205,transform=fig.transFigure,fc=("#FDF5F0" if i==0 else "#EFF8F6"),ec="none"))
        label(fig,.045,y,"DG · A" if arch=="dg-A" else "稠密 · G",12,color)
        for j,(name,caption) in enumerate(options):
            v = result["cohorts"][group]["test"]["scores"][name]
            t = y-j*.159/(len(options)-1)
            label(fig,.159,t,caption,10,color if name==candidate else INK)
            for x,(key,_) in zip(xs,columns):
                label(fig,x,t,f"{100*v[key]:.2f}",10.6,color if name==candidate else INK,"center")
    label(fig,.04,.358,"遗忘用百分点表示，其余列用 %。下图为彩色行减去各自原方案，每个点对应一个种子。",10,MUTED)
    for i,(metric,title) in enumerate((("top1","整体 Top-1 ↑"),("new","新类 Top-1 ↑"),("binary_error","二选一错误 ↓"))):
        x=.044+.322*i
        label(fig,x,.295,title+"   /   百分点",11.5)
        ax=axes(fig,[x+.034,.098,.243,.166],"x")
        for idx,(arch,result) in enumerate(data.items()):
            values=[result["by_seed"][s]["deltas"]["test"][candidates[arch]][metric]*100 for s in seeds]
            yy = np.arange(len(seeds))+(idx-.5)*.28
            color = DG if arch=="dg-A" else DENSE
            ax.hlines(yy,0,values,color=color,lw=1.8)
            ax.scatter(values,yy,s=28,color=color,zorder=3)
        ax.axvline(0,color=MUTED,lw=.8)
        ax.set_yticks(range(len(seeds)),[str(s) for s in seeds])
        ax.set_ylim(len(seeds)-.55,-.45)
        ax.margins(x=.08)
    for i,(arch,caption) in enumerate((("dg-A","橙色   DG · A"),("dense-G","绿色   稠密 · G"))):
        change = "常规训练加 5% 噪声，续训 20 轮" if candidates[arch]=="noise_head20" else "只把分类头续训从 20 轮缩短到 5 轮"
        label(fig,.04+i*.45,.032,caption+"   /   "+change,10,DG if i==0 else DENSE)
    fig.savefig(root/filename)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--confirm",action="store_true",help="Include the locked dense noise confirmation runs.")
    args=parser.parse_args()
    data=collect(args.root,ARCHES,PREVIOUS+NEW,True,args.confirm)
    write(args.root/"summary.json",data)
    plot(args.root,data,"all","comparison.png")
    plot(args.root,data,"previous","original-seeds.png")
