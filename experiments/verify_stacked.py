"""Rescore paired head checkpoints from raw tokens and count prediction changes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from refit_heads import BATCH, digest
from stack_readout import ARCHES, CPU, BirdClassifier, FeatureCache, load, protocol_for, read, write
from scn_cp.metrics import evaluate_separation


def transitions(y, before, after, boundary):
    result = {}
    for part, mask in (("old",y<boundary), ("new",y>=boundary)):
        fixed = int((mask & (before!=y) & (after==y)).sum())
        broken = int((mask & (before==y) & (after!=y)).sum())
        result[part] = dict(total=int(mask.sum()), fixed=fixed, broken=broken, net=fixed-broken,
                            changed=int((mask & (before!=after)).sum()),
                            predicted_new_before=int((mask & (before>=boundary)).sum()),
                            predicted_new_after=int((mask & (after>=boundary)).sum()))
    return result


@torch.inference_mode()
def verify(root, rel, cache):
    base = root/"heads"/rel
    info = read(base/"run.json")
    run = read(Path(info["source"])/"run.json")
    p = protocol_for(cache, run, info["seed"])
    y = p.class_to_column[cache.labels[p.test_indices]]
    boundary = len(p.class_order)-len(p.stages[-1])
    preds, pairs = {}, {}
    arms = [("head20","heads","head20"), ("head5","heads","head5")]
    if "margin" in info["training"]:
        arms.extend([("margin","heads","margin"), ("margin5","short","margin")])
    for name,folder,arm in arms:
        path = root/folder/rel
        stored = read(path/"metrics.json")
        scores = stored["test"][arm]
        ck = load(path/f"{arm}.pt")
        model = BirdClassifier(**ck["model_args"]).eval()
        model.load_state_dict(ck["model_state_dict"])
        pred = np.concatenate([model(cache.read(p.test_indices[i:i+BATCH]).float()).argmax(1).numpy()
                               for i in range(0,len(y),BATCH)])
        assert digest(pred)==scores["prediction_sha256"]
        assert np.bincount(y[pred==y],minlength=len(p.class_order)).tolist()==scores["hits"]
        sep = evaluate_separation(model, cache, p.validation_indices, p.test_indices, p.class_to_column,
                                  CPU, BATCH, 25, "patch-mean")
        assert [row["class_ids"] for row in sep["pairs"]]==stored["pairs"]
        for k,metric in (("binary_error","pairwise_error_rate"),("auc","pairwise_auc"),
                         ("confusion","cross_species_confusion_rate"),("gap","cosine_gap")):
            assert abs(scores["scores"][k]-sep[metric]) < 1e-7
        preds[name] = pred
        pairs[name] = sep["pairs"]
    changes = {a+"_vs_"+b:transitions(y,preds[b],preds[a],boundary)
               for a,b in (("head5","head20"),("margin5","head20"),("margin5","head5"),("margin","head20"))
               if a in preds}
    write(base/"verified.json",dict(changes=changes,pairs=pairs,predictions={k:digest(v) for k,v in preds.items()}))
    print("Verified",rel,changes["head5_vs_head20"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,73,401,509])
    parser.add_argument("--arch",choices=ARCHES,nargs="+",default=ARCHES)
    parser.add_argument("--noise",action="store_true")
    args=parser.parse_args()
    cache=FeatureCache(args.cache)
    for seed in args.seeds:
        for arch in args.arch:
            verify(args.root,Path("noise" if args.noise else "clean")/f"seed-{seed}"/arch,cache)
