"""Match the five-epoch readout used in the DG-A noise comparison."""
from pathlib import Path
import argparse

import numpy as np
import torch

from refit_heads import (BirdClassifier, FeatureCache, digest, encode, evaluate, fit, make_pool,
                         means, read, schedule, verify_source, write)
from stack_readout import load
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plot_baselines import DENSE, DG, INK, MUTED, axes, label


def plot(dest, report):
    fig = Figure(figsize=(12, 5.2), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig,.035,.925,"DG 加噪方案与基线的比较",18)
    label(fig,.035,.835,"CUB 200 类  /  种子 42、73 等权均值  /  末阶段均衡续训 5 轮，原头对照除外  /  单位 %",10,MUTED)
    rows = [("dg_original","标准 DG 原头"),("dg","标准 DG"),("dg_noise","标准 DG 加噪"),
            ("A","DG A"),("A_noise","DG A 加噪"),("dense","稠密回放")]
    for col,(key,caption) in enumerate([("top1","Top-1 ↑"),("binary","二选一错误 ↓"),("new","新类 Top-1 ↑")]):
        x = .177 + col*.28
        label(fig,x,.725,caption,12)
        ax = axes(fig,[x,.125,.213,.54],"x")
        for i,(name,title) in enumerate(rows):
            c = DG if name=="A_noise" else DENSE if name=="dense" else INK
            vals = [100*r["scores"][name][key] for r in report["by_seed"].values()]
            ax.plot(vals,[i,i],color=MUTED,lw=1.4,marker="o",ms=4,mfc="white")
            value = 100*report["scores"][name][key]
            ax.scatter(value,i,color=c,s=35,zorder=3,marker="D")
            y = .665-(i+.5)*.54/len(rows)
            if not col:
                label(fig,.036,y,title,11,c)
            label(fig,x+.22,y,f"{value:.2f}",10,c)
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_yticks([])
        ax.margins(x=.11)
    label(fig,.035,.031,"圆点为各个种子，菱形为均值。A 在每阶段做随机配对二分类，仅更新投影。",10,MUTED)
    fig.savefig(dest/"comparison.png")


def compare(cache, old, stack, noise, seed, dest):
    folder = f"seed-{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    paired = stack/"heads"/"noise"/folder/"dg-A"
    info = read(paired/"run.json")
    pairs = read(paired/"metrics.json")["pairs"]
    orders = schedule(seed,1000,5)
    assert digest(orders)==info["training"]["head5"]["order_sha256"]
    scores, training = {}, {}
    for name,src in [("dg",old/"baselines"/folder/"replay-dg"),
                     ("dg_noise",noise/folder/"patch-noise"),
                     ("dense",old/"baselines"/folder/"replay-dense")]:
        run, metrics = read(src/"run.json"), read(src/"metrics.json")
        protocol, bank = make_pool(cache,run)
        verify_source(run,run,cache,protocol,seed)
        assert run["class_order"]==info["class_order"] and run["split_sha256"]==info["split_sha256"]
        assert bank.labels.tolist()==info["replay_labels"] and bank.used_bytes==394760000
        assert pairs==[r["class_ids"] for r in metrics["separation"]["pairs"]]
        assert run["arguments"]["descriptor_source"]=="patch-only"
        assert run["arguments"].get("patch_noise_std",0)==(.05 if name=="dg_noise" else 0)
        ck = load(src/"model.pt")
        model = BirdClassifier(**ck["model_args"]).eval()
        model.load_state_dict(ck["model_state_dict"])
        z = encode(model,len(bank),lambda rows:bank.read(rows)[0])
        targets = torch.from_numpy(protocol.class_to_column[bank.labels])
        idx = protocol.test_indices
        held = encode(model,len(idx),lambda rows:cache.read(idx[rows]))
        def assess():
            return evaluate(model,held,cache.labels[idx],protocol,pairs,metrics)["scores"]
        scores[name+"_original"]=assess()
        assert scores[name+"_original"]["top1"]==metrics["final_accuracy"]
        head = fit(model,z,targets,orders,seed,fresh=False)
        assert (head["steps"],head["draws"],head["parameters"])==(160,5000,409600)
        assert all(torch.equal(ck["model_state_dict"][k],v) for k,v in model.state_dict().items()
                   if k!="class_weights")
        if name!="dg_noise":
            ref = read(old/"heads"/folder/f"{name}-base"/"metrics.json")
            assert head["history"]==ref["training"]["warm"]["history"][:5]
        training[name]=dict(source=str(src),head=head)
        torch.save(dict(ck,model_state_dict=model.state_dict()),dest/f"{name}.pt")
        scores[name]=assess()
        print(seed,name,scores[name]["top1"],flush=True)
    for name,variant in (("A","clean"),("A_noise","noise")):
        where = stack/"heads"/variant/folder/"dg-A"
        ref = read(where/"run.json")
        assert ref["training"]["head5"]["order_sha256"]==digest(orders)
        raw = read(where/"metrics.json")["test"]["head5"]["scores"]
        scores[name]={k:raw["binary_error" if k=="binary" else k] for k in scores["dg"] if k!="predicted_new"}
    scores={a:{k:v[k] for k in scores["A"]} for a,v in scores.items()}
    deltas = {key:{k:scores["A_noise"][k]-v[k] for k in v} for key,v in scores.items()}
    write(dest/"training.json",dict(training=training,seed=seed,order=digest(orders),pairs=pairs))
    return dict(scores=scores,deltas=deltas)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--old",type=Path,default=Path("runs/patch-only-20261212"))
    parser.add_argument("--stack",type=Path,default=Path("runs/stacked-20261213"))
    parser.add_argument("--noise",type=Path,default=Path("runs/patch-noise-20261212"))
    args=parser.parse_args()
    cache=FeatureCache(Path("artifacts/cub-dinov2-b14"))
    rows={s:compare(cache,args.old,args.stack,args.noise,s,args.out/f"seed-{s}") for s in (42,73)}
    report=dict(by_seed=rows)
    for field in ("scores","deltas"):
        report[field]={k:means([r[field][k] for r in rows.values()]) for k in rows[42][field]}
    write(args.out/"summary.json",report)
    plot(args.out,report)
