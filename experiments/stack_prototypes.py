"""Fold class prototypes from the budgeted replay into a single shared cosine head."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from refit_heads import digest
from stack_readout import (ARCHES, FeatureCache, assess, check_source, encode, load, read, write)


def prototypes(codes, columns, seen):
    # Class order is different from replay storage order. Missing classes may occur in smoke tests.
    count = torch.bincount(columns, minlength=seen)
    centers = codes.new_zeros(seen, codes.shape[1])
    centers.index_add_(0, columns, F.normalize(codes, dim=1))
    centers /= count.clamp_min(1)[:, None]
    return F.normalize(centers, dim=1), count


def combine(weights, centers, count, only=False):
    unit = F.normalize(weights, dim=1)
    direction = centers if only else F.normalize(unit + centers, dim=1)
    valid = (count > 0) & (direction.norm(dim=1) > 0)
    return torch.where(valid[:, None], direction, weights)


@torch.no_grad()
def trial(cache, branch, dest, smoke=False):
    info = read(branch/"run.json")
    src = Path(info["source"])
    _, metrics, p, state, model, x, labels, _ = check_source(
        src, cache, info["arch"], info["seed"], info["noise"], smoke)
    assert info["replay_labels"] == labels.tolist()
    y = torch.from_numpy(p.class_to_column[labels])
    dest.mkdir(exist_ok=False, parents=True)
    records = {}
    full, short = ("head2","head1") if smoke else ("head20","head5")
    for name, source in (("prototype",full), ("fused",full), ("short_fused",short), ("margin_fused","margin")):
        ck = load(branch/f"{source}.pt")
        model.load_state_dict(ck["model_state_dict"])
        assert digest(model.class_weights.numpy()) == info["training"][source]["head"]["final_sha256"]
        centers, count = prototypes(encode(model,x), y, len(p.class_order))
        if not smoke:
            assert (count == 5).all()
        model.class_weights.copy_(combine(model.class_weights,centers,count,name=="prototype"))
        records[name] = dict(source=source, head=dict(final_sha256=digest(model.class_weights.numpy())))
        torch.save(dict(ck,model_state_dict=model.state_dict()),dest/f"{name}.pt")
    write(dest/"run.json",dict(branch=str(branch),counts=count.tolist(),training=records,extra_steps=0))
    result = assess(cache, p, model, state, dest, records, metrics, smoke)
    print(dest, " ".join(f'{a}={v["scores"]["top1"]:.3%}' for a,v in result["validation"].items()),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--arch",nargs="+",choices=ARCHES,default=ARCHES)
    parser.add_argument("--cache",type=Path,default=Path("artifacts/cub-dinov2-b14"))
    parser.add_argument("--noise",action="store_true")
    args = parser.parse_args()
    if not args.seeds:
        paths = sorted((args.root/"checks").glob("*/run.json"))
        assert len(paths)==4
        for path in paths:
            src = Path(read(path)["source"])
            cache = FeatureCache(Path(read(src/"run.json")["arguments"]["cache"]))
            trial(cache,path.parent,args.root/"probe-smoke"/path.parent.name,True)
    else:
        cache = FeatureCache(args.cache)
        for seed in args.seeds:
            for arch in args.arch:
                rel = Path("noise" if args.noise else "clean")/f"seed-{seed}"/arch
                trial(cache,args.root/"heads"/rel,args.root/"prototypes"/rel)
