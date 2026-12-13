"""Paired pixel-level interventions for evaluation only; no training split is encoded here."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scn_cp.features import (DINOV2_REPO, FeatureCache, IMAGENET_MEAN, IMAGENET_STD,
                             _load_backbone, _preprocess, _read_cub_index)
from scn_cp.metrics import _hard_pairs
from scn_cp.protocol import make_protocol
from scn_cp.runtime import resolve_device


def locations(root, cache, selected, side):
    index = _read_cub_index(root)
    assert np.array_equal(index.image_ids, cache.image_ids) and np.array_equal(index.labels, cache.labels)
    assert np.array_equal(index.is_train, cache.is_train)
    beaks = {}
    for line in (root / "parts/part_locs.txt").read_text().splitlines():
        uid, part, x, y, visible = line.split()
        if part == "2" and int(visible):
            beaks[int(uid)] = (float(x), float(y))
    for row in np.flatnonzero(~cache.is_train & np.isin(cache.labels, selected)):
        uid = int(cache.image_ids[row])
        if uid not in beaks:
            continue
        path = index.paths[row]
        with Image.open(path) as im:
            w, h = im.size
        rw, rh = w * 256 // min(w,h), h * 256 // min(w,h)
        x, y = beaks[uid]
        x = int(np.floor(x * rw / w - round((rw - 224) / 2)))
        y = int(np.floor(y * rh / h - round((rh - 224) / 2)))
        if not (0 <= x < 224 and 0 <= y < 224):
            continue
        left, top = [int(np.clip(v - side // 2, 0, 224 - side)) for v in (x, y)]
        rng = np.random.default_rng([20261211, uid])
        while True:
            rx, ry = map(int, rng.integers(0, 225 - side, size=2))
            if abs(rx - left) >= side or abs(ry - top) >= side:
                break
        yield dict(row=int(row), image_id=uid, beak=[left, top], random=[rx, ry]), path


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--device", default="mps")
    args.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    args.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    args.add_argument("--weights", type=Path, default=Path("artifacts/weights/dinov2_vitb14_pretrain.pth"))
    args.add_argument("--dinov2-repo", type=Path, default=Path(torch.hub.get_dir()) / DINOV2_REPO.replace("/", "_").replace(":", "_"))
    args.add_argument("--seeds", type=int, nargs="+", default=[42,73])
    args = args.parse_args()
    cache = FeatureCache(args.cache)
    selected = set()
    for seed in args.seeds:
        p = make_protocol(cache.labels, cache.is_train, 100, 10, .2, seed)
        a,b,_ = _hard_pairs(cache, p.validation_indices, 32, 25)
        selected.update(np.r_[a,b].tolist())
    side = 56
    items = list(locations(args.cub_root, cache, sorted(selected), side))
    print(f"{len(items)} eligible official test images from {len(selected)} classes", flush=True)
    device = resolve_device(args.device)
    model, meta = _load_backbone(args, device)
    assert meta["weights_sha256"] == cache.metadata["weights_sha256"]
    args.output.mkdir(parents=True, exist_ok=False)
    target = np.lib.format.open_memmap(args.output / "masked.npy", mode="w+", dtype=np.float16,
                                      shape=(len(items), 2, 257, 768))
    mean, std = (torch.tensor(v).reshape(3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
    def encode(images):
        features = model.forward_features(torch.stack(images).to(device))
        return torch.cat((features["x_norm_clstoken"][:,None], features["x_norm_patchtokens"]), 1).cpu()
    reference = encode([_preprocess(path,mean,std) for _,path in items[:8]])
    old = cache.read([entry["row"] for entry,_ in items[:8]]).float()
    agreement = torch.nn.functional.cosine_similarity(reference.flatten(1), old.flatten(1)).min().item()
    if agreement < .999:
        raise ValueError(f"Re-encoded features disagree with clean cache: {agreement}")
    print("Minimum clean feature cosine", agreement, flush=True)
    for i in range(0, len(items), 12):
        block = items[i:i+12]
        images = []
        for entry, path in block:
            x = _preprocess(path,mean,std)
            for region in ("beak", "random"):
                l,t = entry[region]
                masked = x.clone()
                masked[:, t:t+side, l:l+side] = 0.
                images.append(masked)
        features = encode(images)
        assert torch.isfinite(features).all()
        target[i:i+len(block)] = features.half().reshape(len(block), 2, 257, 768).numpy()
        if i % 240 == 0:
            print("Encoded", i + len(block), flush=True)
    target.flush()
    details = dict(split="test", side=side, seeds=args.seeds, backbone=meta, classes=sorted(selected),
                   conditions=["beak","random"], clean_min_cosine=agreement, samples=[x for x,_ in items])
    (args.output / "index.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Completed {len(items)} paired occlusions",flush=True)


if __name__ == "__main__":
    main()
