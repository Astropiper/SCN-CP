"""Compare equal update counts with and without a final head-only phase."""
import argparse
from pathlib import Path

from compare_baseline import compare, draw, means
from refit_heads import BirdClassifier, FeatureCache, encode, evaluate, make_protocol, read, write
from stack_readout import load


def report(root, baseline, head5):
    raw = compare(baseline, "replay-dg", str(root/"seed-{seed}"))
    ref = read(head5/"summary.json")
    paired = {}
    for seed in raw["seeds"]:
        key = f"seed-{seed}"
        src = root/key
        run, metrics = read(src/"run.json"), read(src/"metrics.json")
        prior = read(baseline/key/"replay-dg"/"metrics.json")
        warm = read(head5/key/"training.json")["training"]["dg"]["head"]
        stages = metrics["stages"]
        assert prior["stages"][0]["epoch_train_losses"] == stages[0]["epoch_train_losses"]
        assert [s["epochs_trained"] for s in stages] == [10]+[12]*10
        assert sum(s["optimizer_steps"] for s in stages) == 1710 == (
            sum(s["optimizer_steps"] for s in prior["stages"])+warm["steps"])
        assert stages[-1]["replay_bytes_after_stage"]==prior["stages"][-1]["replay_bytes_after_stage"]
        cache = FeatureCache(Path(run["arguments"]["cache"]))
        p = make_protocol(cache.labels,cache.is_train,100,10,.2,seed)
        ck = load(src/"model.pt")
        assert ck["class_order"]==p.class_order.tolist()
        model = BirdClassifier(**ck["model_args"]).eval()
        model.load_state_dict(ck["model_state_dict"])
        idx = p.test_indices
        z = encode(model,len(idx),lambda i:cache.read(idx[i]))
        pairs = [r["class_ids"] for r in metrics["separation"]["pairs"]]
        checks = evaluate(model,z,cache.labels[idx],p,pairs,metrics)["scores"]
        before = ref["by_seed"][str(seed)]["scores"]["dg"]
        after = raw["paired"][seed]["after"]
        keys = ("top1","old","new","forgetting","binary","auc","confusion")
        assert all(abs(checks[k]-after[k])<1e-8 for k in keys)
        row = dict(before={k:before[k] for k in keys},after={k:after[k] for k in keys})
        row["delta"] = {k:after[k]-before[k] for k in keys}
        row["draws"] = {k:sum(s[k] for s in stages) for k in ("new_train_draws","replay_train_draws")}
        paired[seed] = row
    matched = dict(reference="DG + 5 轮均衡续训", seeds=raw["seeds"], paired=paired,
                   means={k:means([row[k] for row in paired.values()]) for k in ("before","after","delta")})
    for name,data in [("original",raw),("head5",matched)]:
        folder = root/name
        folder.mkdir(exist_ok=True)
        write(folder/"comparison.json",data)
        draw(data,folder)
        print(name,data["means"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--baseline",type=Path,default=Path("runs/patch-only-20261212/baselines"))
    parser.add_argument("--head5",type=Path,default=Path("runs/stacked-20261213/baseline5"))
    args=parser.parse_args()
    report(args.root,args.baseline,args.head5)
