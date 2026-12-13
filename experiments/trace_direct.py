"""Draw the highest positive patch contributions using cached tokens alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from trace_classes import to_original
from trace_patches import GRID, location
from scn_cp.attribution import class_paths, decompose
from scn_cp.features import FeatureCache, _read_cub_table
from scn_cp.model import BirdClassifier
from scn_cp.protocol import make_protocol


def regions(values, size, count):
    """Fractions use all positive patch contributions, not only the displayed ones."""
    positive = values.clamp_min(0)
    total = positive.sum().item()
    peak = positive.max().item()
    result = []
    for index in positive.argsort(descending=True, stable=True)[:count].tolist():
        value = positive[index].item()
        if value <= 0:
            break
        loc = location(index)
        result.append(dict(**loc, original_xyxy=to_original(loc["crop_xyxy"], *size),
                           contribution=value, share=value/total, opacity=.25+.75*(value/peak)**.5))
    return result


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.run/"run.json").read_text())
    ck = torch.load(args.run/"model.pt", map_location="cpu", weights_only=True)
    model = BirdClassifier(**ck["model_args"]).eval()
    model.load_state_dict(ck["model_state_dict"])
    cache = FeatureCache(args.cache)
    if (cache.metadata != ck["encoder_cache"] or cache.metadata != cfg["encoder_cache"]
            or ck["class_order"] != cfg["class_order"] or cache.num_patches != GRID**2):
        raise ValueError("Checkpoint, feature grid or class order mismatch")
    settings = cfg["arguments"]
    protocol = make_protocol(cache.labels, cache.is_train, settings["base_classes"], settings["classes_per_stage"],
                             settings["validation_fraction"], settings["seed"])
    paths = _read_cub_table(args.cub_root/"images.txt")
    if args.unit_rank is not None and not 1 <= args.unit_rank <= model.active_units:
        raise ValueError("Unit rank outside Top-k")
    rows = {int(cache.image_ids[r]): int(r) for r in protocol.validation_indices}
    if not set(args.ids) <= rows.keys():
        raise ValueError("Choose image IDs in the selected seed's validation split")
    result = dict(run=str(args.run), seed=settings["seed"], split="validation", grid=GRID,
                  count=args.count, unit_rank=args.unit_rank, active_units=model.active_units,
                  weights_sha256=cache.metadata.get("weights_sha256"),
                  share="positive patch score divided by sum of all positive patch scores",
                  opacity="0.25 + 0.75 * sqrt(score / image_peak)", images=[])
    args.output.mkdir(parents=True, exist_ok=False)
    for uid in args.ids:
        row = rows[uid]
        source = paths[uid]
        if Path(source).parent.name != cache.class_names[cache.labels[row]]:
            raise ValueError(f"Cache and image labels differ for {uid}")
        with Image.open(args.cub_root/"images"/source) as im:
            size = im.size
        tokens = cache.read([row])
        logits = model(tokens)[0]
        target = logits.argmax().item()
        trace = decompose(model, tokens[0])
        parts = class_paths(model, trace, target)
        torch.testing.assert_close(parts["logit"], logits[target], atol=1e-5, rtol=1e-5)
        if args.unit_rank is None:
            unit = None
            score, values, cls, bias = logits[target], parts["patch"], parts["cls"], parts["bias"]
        else:
            rank = args.unit_rank-1
            unit = trace["units"][rank].item()
            score, values = trace["preactivation"][rank], trace["patch"][rank]
            cls, bias = trace["cls"][rank], trace["bias"][rank]
        top = regions(values, size, args.count)
        entry = dict(image_id=uid, file=source, size=size, prediction=cfg["class_names"][target],
                     ground_truth=cache.class_names[cache.labels[row]], unit=unit,
                     score=score.item(), cls=cls.item(), bias_and_offset=bias.item(),
                     positive=values.clamp_min(0).sum().item(), negative=values.clamp_max(0).sum().item(),
                     reconstruction_error=abs((values.sum()+cls+bias-score).item()),
                     top_share=sum(item["share"] for item in top), top=top)
        result["images"].append(entry)
        np.savez_compressed(args.output/f"{uid}.npz", units=trace["units"].numpy(),
                            patch=values.numpy(), unit_patch=trace["patch"].numpy(),
                            unit_query_patch=trace["paths"].numpy(), gain=parts["gain"].numpy(),
                            class_unit_patch=parts["by_unit"].numpy(), attention=trace["attention"].numpy())
        print(uid, entry["prediction"], f'{len(top)} patches, share {entry["top_share"]:.2%}')
    (args.output/"direct.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    from plot_direct import plot
    plot(args.output, args.cub_root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/baselines-20261211/seed-42/replay-dg"))
    p.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    p.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", default=[2857, 6175, 861, 502, 900, 4203])
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--unit-rank", type=int, help="Trace a single winning unit by 1-based activation rank")
    args = p.parse_args()
    if not 1 <= args.count <= GRID**2 or len(set(args.ids)) != len(args.ids):
        p.error("Use distinct IDs and a valid positive patch count")
    run(args)
