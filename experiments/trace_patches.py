"""Explain one image's Top-k units, optionally re-encoding every single-patch occlusion."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scn_cp.attribution import decompose, intervention, without_each_patch
from scn_cp.features import (DINOV2_REPO, FeatureCache, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                             PATCH_SIZE, _load_backbone, _preprocess, _read_cub_table)
from scn_cp.model import BirdClassifier
from scn_cp.protocol import make_protocol

GRID = IMAGE_SIZE // PATCH_SIZE


def occluded_images(image, batch_size):
    for batch in torch.arange(GRID**2).split(batch_size):
        images = image.repeat(len(batch), 1, 1, 1)
        for sample, index in zip(images, batch.tolist()):
            row, col = divmod(index, GRID)
            sample[:, row*PATCH_SIZE:(row+1)*PATCH_SIZE, col*PATCH_SIZE:(col+1)*PATCH_SIZE] = 0
        yield images


def pixel_effects(args, cache, image, tokens, model, units):
    encoder, meta = _load_backbone(args, torch.device("cpu"))
    if meta["weights_sha256"] != cache.metadata["weights_sha256"]:
        raise ValueError("Encoder checkpoint does not match the clean cache")

    def encode(batch):
        features = encoder.forward_features(batch)
        return torch.cat((features["x_norm_clstoken"][:, None], features["x_norm_patchtokens"]), 1).half()

    clean = encode(image[None])[0]
    cosine = F.cosine_similarity(clean.float().flatten(), tokens.float().flatten(), dim=0).item()
    if cosine < .999:
        raise ValueError(f"Clean re-encoding disagrees with cached features ({cosine:.6f})")
    blocks = (encode(batch) for batch in occluded_images(image, args.batch_size))
    return intervention(model, units, clean, blocks), cosine


def location(p):
    row, col = divmod(p, GRID)
    return dict(patch_id=p, row=row+1, column=col+1, token_index=p+1,
                crop_xyxy=[col*PATCH_SIZE, row*PATCH_SIZE, (col+1)*PATCH_SIZE, (row+1)*PATCH_SIZE])


def effect(result, i, p):
    clean, drop = result["original"][i].item(), result["drop"][i, p].item()
    return dict(**location(p), original=clean, after=clean-drop, drop=drop,
                original_rank=result["original_rank"][i].item(), rank=result["rank"][i, p].item(),
                retained=result["retained"][i, p].item())


def summarize(trace, checks):
    rows = []
    for i, unit in enumerate(trace["units"].tolist()):
        p = trace["patch"][i].argmax().item()
        row = dict(unit=unit, rank=i+1, preactivation=trace["preactivation"][i].item(),
                   response=trace["response"][i].item(), code=trace["code"][i].item(),
                   cls=trace["cls"][i].item(), bias=trace["bias"][i].item(),
                   patch_sum=trace["patch"][i].sum().item(),
                   max_patch=dict(**location(p), value=trace["patch"][i, p].item(),
                                  by_query=trace["paths"][i, :, p].tolist(),
                                  attention=trace["attention"][:, p].tolist()))
        for name, result in checks.items():
            peak = result["drop"][i].argmax().item()
            row[name] = dict(at_max_patch=effect(result, i, p), max_drop=effect(result, i, peak))
        rows.append(row)
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/baselines-20261211/seed-42/replay-dg"))
    p.add_argument("--image-id", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    p.add_argument("--pixel-check", action="store_true", help="Mask each 14x14 tile before DINOv2")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--weights", type=Path, default=Path("artifacts/weights/dinov2_vitb14_pretrain.pth"))
    p.add_argument("--dinov2-repo", type=Path, default=Path(torch.hub.get_dir()) /
                   DINOV2_REPO.replace("/", "_").replace(":", "_"))
    args = p.parse_args()
    if args.batch_size < 1 or args.output.exists():
        p.error("Use a positive batch size and a new output directory")
    cfg = json.loads((args.run / "run.json").read_text())
    ck = torch.load(args.run / "model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**ck["model_args"]).eval()
    model.load_state_dict(ck["model_state_dict"])
    cache = FeatureCache(args.cache)
    if (ck["encoder_cache"] != cache.metadata or cfg["encoder_cache"] != cache.metadata
            or ck["class_order"] != cfg["class_order"] or cache.num_patches != GRID**2):
        p.error("Incompatible checkpoint, configuration or encoder cache")
    ids = np.flatnonzero(cache.image_ids == args.image_id)
    if not len(ids):
        p.error("Unknown CUB image ID")
    row = int(ids[0])
    settings = cfg["arguments"]
    protocol = make_protocol(cache.labels, cache.is_train, settings["base_classes"], settings["classes_per_stage"],
                             settings["validation_fraction"], settings["seed"])
    split = "test" if not cache.is_train[row] else "validation" if row in protocol.validation_indices else "train"
    source = _read_cub_table(args.cub_root / "images.txt")[args.image_id]
    if Path(source).parent.name != cache.class_names[cache.labels[row]]:
        p.error("Image and cache labels disagree")
    mean, std = [torch.tensor(x).reshape(3, 1, 1) for x in (IMAGENET_MEAN, IMAGENET_STD)]
    image = _preprocess(args.cub_root / "images" / source, mean, std)
    tokens = cache.read([row])[0]
    trace = decompose(model, tokens)
    units = trace["units"]
    checks = {"token": intervention(model, units, tokens, without_each_patch(tokens, args.batch_size))}
    meta = dict(run=str(args.run), seed=settings["seed"], image_id=args.image_id, split=split, file=source,
                grid=GRID, patch_size=PATCH_SIZE, weights_sha256=cache.metadata.get("weights_sha256"),
                reconstruction_max_abs=trace["residual"].abs().max().item())
    if args.pixel_check:
        checks["pixel"], meta["clean_cosine"] = pixel_effects(args, cache, image, tokens, model, units)
    rows = summarize(trace, checks)
    meta["units"] = rows
    args.output.mkdir(parents=True)
    (args.output / "trace.json").write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    arrays = {key: value.numpy() for key, value in trace.items()}
    arrays.update({f"{name}_{key}": v.numpy() for name, result in checks.items() for key, v in result.items()})
    arrays["rgb"] = ((image*std+mean).permute(1, 2, 0)*255).round().byte().numpy()
    np.savez_compressed(args.output/"maps.npz", **arrays)
    print(f"Saved {len(rows)} winners for {source} ({split}), max error {meta['reconstruction_max_abs']:.3g}")
    from plot_patch_trace import plot
    plot(args.output, 1)


if __name__ == "__main__":
    main()
