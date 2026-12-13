"""Compare a future experiment with one reference, using matching seeds and evaluation data."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from plot_baselines import DENSE, DG, INK, MUTED, axes, label
from summarize_baselines import GROUPS, difference, means, read, scores


def compare(baseline, reference, candidate):
    summary = read(baseline / "summary.json")
    rows = {}
    for seed in summary["seeds"]:
        ref = baseline / f"seed-{seed}" / reference
        trial = Path(candidate.format(seed=seed))
        a, b = (read(path / "run.json") for path in (ref, trial))
        ma, mb = (read(path / "metrics.json") for path in (ref, trial))
        for key in ("encoder_cache", "split_sha256", "class_order", "stages", "trainable_parameters",
                    "optimizer", "device", "torch_version"):
            if key not in b or a[key] != b[key]:
                raise ValueError(f"Cannot pair {trial}: {key} differs or is missing")
        if (a["arguments"]["seed"] != seed or b["arguments"]["seed"] != seed
                or ma["evaluation_split"] != mb["evaluation_split"]
                or [p["class_ids"] for p in ma["separation"]["pairs"]] !=
                   [p["class_ids"] for p in mb["separation"]["pairs"]]):
            raise ValueError(f"Cannot pair {trial}: check seeds, evaluation split and species pairs")
        changes = {k: [a["arguments"].get(k), b["arguments"].get(k)]
                   for k in a["arguments"].keys() | b["arguments"].keys()
                   if k not in {"command", "output", "cache", "device"}
                   and a["arguments"].get(k) != b["arguments"].get(k)}
        if rows and changes != next(iter(rows.values()))["changed_arguments"]:
            raise ValueError("The intervention must be consistent across seeds")
        before, after = scores(ma), scores(mb)
        rows[seed] = dict(source=str(trial), changed_arguments=changes, before=before, after=after,
                          delta=difference(after, before))
    return {"reference": reference, "seeds": summary["seeds"], "paired": rows,
            "means": {k: means([r[k] for r in rows.values()]) for k in ("before", "after", "delta")}}


def draw(result, output):
    values = result["means"]
    cols = {"top1": "Top-1 ↑", "binary": "二选一错误 ↓", "confusion": "互混 ↓", "auc": "种对 AUC ↑",
            "old": "旧类 ↑", "new": "新类 ↑", "forgetting": "遗忘 ↓"}
    keys = [k for k in cols if values["delta"][k] is not None]
    fig = Figure(figsize=(10, 2.5+.53*len(keys)), dpi=150)
    FigureCanvasAgg(fig)
    label(fig, .055, .91, f'新实验与 {result["reference"]} 的配对比较', 17)
    label(fig, .055, .815, "差值为新实验减基线（百分点）    /    种子 " + "、".join(map(str, result["seeds"])), 10, MUTED)
    for x, caption in [(.26, "基线"), (.385, "新实验"), (.51, "差值")]:
        label(fig, x, .732, caption, color=MUTED, align="center")
    ax = axes(fig, [.615, .155, .34, .53], "x")
    ax.set(ylim=(-.5, len(keys)-.5), yticks=[])
    ax.axvline(0, color=INK, lw=.9)
    for i, k in enumerate(reversed(keys)):
        y = .155+.53*(i+.5)/len(keys)
        label(fig, .055, y, cols[k])
        delta = values["delta"][k]*100
        for x, field in [(.26, "before"), (.385, "after")]:
            label(fig, x, y, f'{100*values[field][k]:.2f}', align="center")
        color = DENSE if (delta > 0) == cols[k].endswith("↑") else DG
        label(fig, .51, y, f"{delta:+.2f}", color=color, align="center")
        ax.barh(i, delta, height=.42, color=color)
        ax.scatter([100*r["delta"][k] for r in result["paired"].values()], [i]*len(result["seeds"]),
                   s=24, facecolors="white", edgecolors=INK, zorder=3)
    label(fig, .055, .045, "条形表示平均变化，圆点表示各个种子。准确率、错误率、互混率和 AUC 用 % 表示，遗忘用百分点表示。", 9, MUTED)
    fig.savefig(output / "comparison.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--reference", choices=GROUPS, required=True)
    p.add_argument("--candidate", required=True, help="Run directory pattern containing {seed}")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.baseline, args.reference, args.candidate)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                          allow_nan=False) + "\n", encoding="utf-8")
    draw(result, args.output)
