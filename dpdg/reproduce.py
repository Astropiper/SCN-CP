"""Reproduce M1 and M6 without training unrelated controls.

Run from the source root with python -m dpdg.reproduce. The reference file
is read only after training. No reference values are used by the optimizer.
"""
import argparse
import math
import statistics
import subprocess
import sys
from collections import defaultdict

import torch

from .common import (
    ROOT,
    RUN,
    SEEDS,
    SPECS,
    V,
    bank_check,
    complete,
    jobs,
    path_cache,
    read,
    readcsv,
)
from . import score

FIELDS = ("top1", "old", "new", "forgetting", "pair_err", "mutual")
ARMS = ("M1", "M6")
# Two-sided Student t, 95% confidence interval for 2, 3, 4 or 5 paired runs.
CRITICAL = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445}


def select(study, arms, seeds):
    tags = {"cub": {0}, "transfer": {0, 2, 3, 6}, "full": set(range(7))}[study]
    selected = [j for j in jobs() if j.tag in tags and j.arm in arms and j.s in seeds]
    assert (
        len(selected)
        == len(set(arms)) * len(set(seeds)) * {"cub": 1, "transfer": 10, "full": 17}[study]
    )
    return selected


def run(module, *args):
    cmd = [sys.executable, "-u", "-m", "dpdg." + module, *map(str, args)]
    print("Running", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def preflight(banks, scoring):
    if not scoring and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. Install a CUDA-enabled PyTorch build and check the driver."
        )
    missing = []
    for ds, enc in banks:
        if scoring:
            required = [path_cache(ds, enc) / "READY.json"]
        else:
            required = [ROOT / "data" / SPECS[ds][0]]
            if ds == "cub":
                required.extend(
                    required[0] / name
                    for name in (
                        "images",
                        "classes.txt",
                        "images.txt",
                        "train_test_split.txt",
                        "image_class_labels.txt",
                        "bounding_boxes.txt",
                        "parts/part_locs.txt",
                    )
                )
            spec = read(ROOT / "config" / (enc[:6] + ".json"))
            required.append(ROOT / spec["path"])
            if enc == "dinov2-b14":
                required.append(ROOT / "artifacts/dinov2/hubconf.py")
        missing.extend(str(f.relative_to(ROOT)) for f in required if not f.exists())
    if not scoring and len(banks) > 1:
        from importlib.util import find_spec

        modules = [m for m in ("timm", "torchvision", "scipy", "safetensors") if not find_spec(m)]
        if modules:
            raise SystemExit(
                "Install requirements.txt first. Missing modules: " + ", ".join(modules)
            )
    if missing:
        raise SystemExit("Missing inputs (see README):\n  " + "\n  ".join(sorted(set(missing))))


def collect(selected):
    score.duplicates()
    audits = {}
    rows = []
    for j in selected:
        if not complete(j):
            raise SystemExit(f"Missing job {j.i}, {j.d}. Run without --score-only.")
        cfg = read(j.d / "config.json")
        bank = path_cache(j.ds, j.enc)
        if cfg["features"] != read(bank / "READY.json")["sha256"] or cfg["backbone"] != read(
            bank / "metadata.json"
        ):
            raise SystemExit(f"Job {j.i} uses another cache. Use a clean work directory.")
        audit = read(j.d / "audit.json")
        key = (j.ds, j.enc, j.mode, j.s)
        if audits.setdefault(key, audit) != audit:
            raise RuntimeError(f"Different training or replay schedule: {key}")
        history = read(j.d / "stages.json")
        record = read(j.d / "DONE.json")
        if not read(j.d / "reload.json")["exact"]:
            raise RuntimeError(f"Reload check failed: {j.i}")
        for head in ("source", "warm") if j.replay else ("source",):
            rows.append(score.metric(j, head, history, record))
    return rows


def aggregate(rows, seeds, arms):
    groups = defaultdict(dict)
    keys = ("batch", "dataset", "encoder", "protocol", "width", "k", "head")
    for row in rows:
        key = tuple(row[k] for k in keys)
        mapping = groups[key].setdefault(row["arm"], {})
        if row["seed"] in mapping:
            raise RuntimeError(f"Duplicate seed: {key}")
        mapping[row["seed"]] = row
    means, diffs = [], []
    for key, models in groups.items():
        meta = dict(zip(keys, key), n=len(seeds))
        assert set(models) == set(arms)
        for arm, samples in models.items():
            assert set(samples) == set(seeds)
            summary = dict(meta, arm=arm)
            for name in FIELDS:
                values = [samples[s][name] for s in seeds]
                valid = [x for x in values if x is not None]
                assert len(valid) in (0, len(seeds))
                summary[name] = statistics.mean(valid) if valid else None
                summary[name + "_sd"] = statistics.stdev(valid) if len(valid) > 1 else None
            means.append(summary)
        if set(models) != set(ARMS):
            continue
        for field in FIELDS:
            if models["M1"][seeds[0]][field] is None:
                continue
            delta = [models["M6"][s][field] - models["M1"][s][field] for s in seeds]
            avg = statistics.mean(delta)
            half = (
                CRITICAL[len(seeds)] * statistics.stdev(delta) / math.sqrt(len(seeds))
                if len(seeds) > 1
                else None
            )
            diffs.append(
                dict(
                    meta,
                    metric=field,
                    contrast="M6-M1",
                    mean=avg,
                    low=avg - half if half is not None else None,
                    high=avg + half if half is not None else None,
                    **{f"s{s}": value for s, value in zip(seeds, delta)},
                )
            )
    return means, diffs


def compare(rows):
    ref = {(int(x["id"]), x["head"]): x for x in readcsv(ROOT / "config/reference.csv")}
    output = []
    for x in rows:
        target = ref[x["id"], x["head"]]
        for name in (
            "arm",
            "dataset",
            "encoder",
            "protocol",
            "seed",
            "width",
            "k",
            "steps",
            "test_n",
        ):
            if str(x[name]) != target[name]:
                raise RuntimeError(f"Protocol mismatch: job {x['id']}, {name}")
        record = {k: x[k] for k in ("id", "arm", "seed", "head")}
        for name in FIELDS:
            if target[name] == "":
                assert x[name] is None
                record[name + "_delta"] = None
            else:
                record[name + "_delta"] = x[name] - float(target[name])
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["cub", "transfer", "full"], default="cub")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--parallel", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print job counts without data or GPU")
    parser.add_argument(
        "--strict", action="store_true", help="Fail if any metric differs by >1e-6 pp"
    )
    a = parser.parse_args()
    if a.batch_size < 1 or len(set(a.seeds)) != len(a.seeds) or len(set(a.arms)) != len(a.arms):
        parser.error("Use a positive batch size and distinct arms and seeds")
    selected = select(a.study, a.arms, a.seeds)
    banks = sorted({(j.ds, j.enc) for j in selected})
    print(
        "Jobs:",
        len(selected),
        "evaluation rows:",
        sum(1 + int(j.replay) for j in selected),
        "feature banks:",
        len(banks),
        flush=True,
    )
    if a.plan:
        return
    preflight(banks, a.score_only)
    if not a.score_only:
        for ds, enc in banks:
            run("cache", ds, enc, "--batch-size", a.batch_size)
        run(
            "train",
            "--study",
            a.study,
            "--arms",
            *a.arms,
            "--seeds",
            *a.seeds,
            "--parallel",
            a.parallel,
        )
    inputs = read(ROOT / "config/inputs.json")
    input_diffs = []
    for ds, enc in banks:
        bank = bank_check(ds, enc)
        if inputs[ds]["index_sha256"] != bank.metadata["index_sha256"]:
            input_diffs.append(f"{ds} image list or bytes")
        if inputs[ds][enc] != read(path_cache(ds, enc) / "READY.json")["sha256"]:
            input_diffs.append(f"{ds} {enc} feature bank")
    if input_diffs:
        print("Input differences:", ", ".join(sorted(set(input_diffs))))
    rows = collect(selected)
    means, diffs = aggregate(rows, a.seeds, a.arms)
    folder = RUN / "comparison" / a.study / ("-".join(a.arms) + "_" + "-".join(map(str, a.seeds)))
    folder.mkdir(parents=True, exist_ok=True)
    score.write(folder / "by_seed.csv", rows)
    score.write(folder / "summary.csv", means)
    if diffs:
        score.write(folder / "paired.csv", diffs)
    checks = compare(rows)
    score.write(folder / "reference_delta.csv", checks)
    mismatch = sum(any(abs(r[field + "_delta"] or 0) > 1e-6 for field in FIELDS) for r in checks)
    for r in means:
        if r["batch"] == 0:
            suffix = f" +/- {r['top1_sd']:.4f}" if r["top1_sd"] is not None else ""
            print(f"CUB {r['arm']} {r['head']} Top-1 (%) {r['top1']:.4f}{suffix}")
    print(
        f"Output: {folder.relative_to(V)}. Rows differing from reference: {mismatch}/{len(rows)}."
    )
    if (mismatch or input_diffs) and a.strict:
        raise SystemExit(
            "Strict check failed. Inspect input hashes and reference_delta.csv (percentage points)."
        )


if __name__ == "__main__":
    main()
