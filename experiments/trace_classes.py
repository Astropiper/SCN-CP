"""Trace full-image occlusions through frozen DINOv2, DG and the cosine classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from trace_patches import GRID, location, occluded_images
from scn_cp.attribution import decompose, without_each_patch
from scn_cp.features import (DINOV2_REPO, FeatureCache, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                             RESIZE_SIZE, _load_backbone, _preprocess, _read_cub_table)
from scn_cp.model import BirdClassifier
from scn_cp.protocol import make_protocol


def to_original(box, width, height):
    """Map continuous pixel edges back through the exact center crop and bicubic resize."""
    rw, rh = (dim * RESIZE_SIZE // min(width, height) for dim in (width, height))
    x, y = round((rw-IMAGE_SIZE)/2), round((rh-IMAGE_SIZE)/2)
    return [(v + offset) * scale for v, offset, scale in
            zip(box, (x, y, x, y), (width/rw, height/rh, width/rw, height/rh))]


def class_effects(model, clean_code, codes, target):
    """Decompose change in fixed target logit, including new as well as lost winners."""
    direction = F.normalize(model.class_weights[target], dim=0) * model.logit_scale
    terms = (clean_code - codes) * direction
    clean_scores = model.classify(clean_code)
    scores = model.classify(codes)
    drop = clean_scores[target] - scores[:, target]
    torch.testing.assert_close(terms.sum(1), drop, atol=1e-5, rtol=1e-5)
    rivals = scores.clone()
    rivals[:, target] = -torch.inf
    return dict(drop=drop, terms=terms, margin=scores[:, target]-rivals.max(1).values,
                predicted=scores.argmax(1), lost=((codes == 0) & (clean_code > 0)).sum(1))


def analyze(args, uid, cfg, cache, model, encoder, paths, protocol):
    rows = np.flatnonzero(cache.image_ids == uid)
    if not len(rows) or rows[0] not in protocol.validation_indices:
        raise ValueError(f"Image {uid} must be in this seed's validation split")
    idx = int(rows[0])
    source = paths[uid]
    if Path(source).parent.name != cache.class_names[cache.labels[idx]]:
        raise ValueError("CUB class and cache label disagree")
    path = args.cub_root / "images" / source
    with Image.open(path) as im:
        width, height = im.size
    mean, std = [torch.tensor(x).reshape(3, 1, 1) for x in (IMAGENET_MEAN, IMAGENET_STD)]
    image = _preprocess(path, mean, std)

    def encode(batch):
        f = encoder.forward_features(batch)
        return torch.cat([f["x_norm_clstoken"][:, None], f["x_norm_patchtokens"]], 1).half()

    clean = encode(image[None])
    cached = cache.read([idx])
    cosine = F.cosine_similarity(clean.float().flatten(), cached.float().flatten(), dim=0).item()
    code = model.encode(clean)[0]
    scores = model.classify(code)
    target, rival = scores.topk(2).indices.tolist()
    if cosine < .999 or model(cached).argmax().item() != target:
        raise ValueError(f"Image {uid} did not reproduce the cached prediction")
    trace = decompose(model, clean[0])
    units = trace["units"]
    classes = cfg["class_names"]
    pixel_codes = torch.cat([model.encode(encode(batch)) for batch in occluded_images(image, args.batch_size)])
    deleted = torch.cat([model.encode(batch) for batch in without_each_patch(clean[0], args.batch_size)])
    pixel = class_effects(model, code, pixel_codes, target)
    token = class_effects(model, code, deleted, target)
    direct = (model.logit_scale * F.normalize(model.class_weights[target], dim=0)) * code
    torch.testing.assert_close(direct.sum(), scores[target], atol=1e-5, rtol=1e-5)

    def describe(p):
        loc = location(p)
        changed = pixel["terms"][p]
        top = changed.topk(5).indices.tolist()
        return dict(**loc, original_xyxy=to_original(loc["crop_xyxy"], width, height),
                    logit_drop=pixel["drop"][p].item(), margin_after=pixel["margin"][p].item(),
                    prediction_after=classes[pixel["predicted"][p].item()], lost=pixel["lost"][p].item(),
                    token_deletion_drop=token["drop"][p].item(),
                    largest_positive_terms=[dict(unit=u, before=code[u].item(), after=pixel_codes[p,u].item(),
                                                 logit_drop=changed[u].item()) for u in top if changed[u] > 0])

    top = [describe(p) for p in pixel["drop"].argsort(descending=True)[:3].tolist() if pixel["drop"][p]>0]
    result = dict(image_id=uid, file=source, size=[width, height], clean_cosine=cosine,
                  ground_truth=cache.class_names[cache.labels[idx]], prediction=classes[target],
                  runner_up=classes[rival], logit=scores[target].item(), margin=(scores[target]-scores[rival]).item(),
                  top=top, strongest_token_deletion=location(token["drop"].argmax().item()),
                  strongest_unit=units[0].item(), strongest_unit_patch=trace["patch"][0].argmax().item(),
                  max_logit_reconstruction_error=(pixel["terms"].sum(1)-pixel["drop"]).abs().max().item())
    arrays = {f"{name}_{key}": value.numpy() for name, data in (("pixel", pixel), ("token", token))
              for key, value in data.items()}
    np.savez_compressed(args.output/f"{uid}.npz", **arrays, clean_code=code.numpy(), clean_terms=direct.numpy(),
                        units=units.numpy(), query_paths=trace["paths"].numpy(), cls=trace["cls"].numpy(),
                        bias=trace["bias"].numpy(), attention=trace["attention"].numpy())
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/baselines-20261211/seed-42/replay-dg"))
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--weights", type=Path, default=Path("artifacts/weights/dinov2_vitb14_pretrain.pth"))
    p.add_argument("--dinov2-repo", type=Path, default=Path(torch.hub.get_dir()) /
                   DINOV2_REPO.replace("/", "_").replace(":", "_"))
    args = p.parse_args()
    if args.batch_size < 1 or len(args.ids) != len(set(args.ids)):
        p.error("Expected distinct IDs and positive batch size")
    cfg = json.loads((args.run / "run.json").read_text())
    ck = torch.load(args.run/"model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**ck["model_args"]).eval()
    model.load_state_dict(ck["model_state_dict"])
    cache = FeatureCache(args.cache)
    if (cache.metadata != ck["encoder_cache"] or cache.metadata != cfg["encoder_cache"]
            or ck["class_order"] != cfg["class_order"] or cache.num_patches != GRID**2):
        p.error("Incompatible checkpoint, configuration or cache")
    settings = cfg["arguments"]
    protocol = make_protocol(cache.labels, cache.is_train, settings["base_classes"], settings["classes_per_stage"],
                             settings["validation_fraction"], settings["seed"])
    paths = _read_cub_table(args.cub_root / "images.txt")
    encoder, enc = _load_backbone(args, torch.device("cpu"))
    if enc["weights_sha256"] != cache.metadata["weights_sha256"]:
        p.error("DINOv2 weights do not match the feature bank")
    args.output.mkdir(parents=True, exist_ok=False)
    results = dict(run=str(args.run), seed=settings["seed"], split="validation", encoder=enc,
                   criterion="clean predicted class logit minus logit after masking a single 14x14 input tile",
                   grid=GRID, mask="ImageNet mean", images=[])
    for uid in args.ids:
        entry = analyze(args, uid, cfg, cache, model, encoder, paths, protocol)
        results["images"].append(entry)
        (args.output/"classes.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
        print(uid, entry["prediction"], [round(x["logit_drop"],3) for x in entry["top"]], flush=True)
    from plot_class_trace import plot
    plot(args.output, args.cub_root)


if __name__ == "__main__":
    main()
