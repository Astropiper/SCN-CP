from .score import *


def effects(data):
    b = {}
    for r in data:
        key = (
            r["dataset"],
            r["encoder"],
            r["protocol"],
            int(r["width"]),
            int(r["k"]),
            r["arm"],
            r["head"],
            int(r["seed"]),
        )
        assert key not in b
        b[key] = r
    out = []
    for field in ["top1", "old", "new", "forgetting", "mutual", "pair_err", "margin", "clean_top1"]:

        def vector(arm, ds="cub", e=2, w=2048, k=None, mode="replay", head="warm"):
            kk = w if arm in ["M3", "M0"] else k or round(w * 0.1)
            return np.array(
                [
                    float(
                        b[ds, "dinov2-b14" if e == 2 else "dinov3-b16", mode, w, kk, arm, head, s][
                            field
                        ]
                    )
                    for s in SEEDS
                ]
            )

        def row(question, ds, contrast, z):
            avg = float(z.mean())
            se = float(z.std(ddof=1)) / math.sqrt(5)
            out.append(
                dict(
                    metric=field,
                    question=question,
                    dataset=ds,
                    contrast=contrast,
                    mean=avg,
                    low=avg - 2.776445105 * se,
                    high=avg + 2.776445105 * se,
                    **{f"s{s}": float(q) for s, q in zip(SEEDS, z)},
                )
            )

        for ref in ["M1", "M3"]:
            ext = []
            for ds in SPECS:
                z = (vector("M6", ds, 3) - vector(ref, ds, 3)) - (
                    vector("M6", ds, 2) - vector(ref, ds, 2)
                )
                row("encoder", ds, "(M6-" + ref + ") v3 minus v2", z)
                if ds != "cub":
                    ext.append(z)
            row(
                "encoder",
                "non-CUB equal-weight",
                "(M6-" + ref + ") v3 minus v2",
                np.mean(ext, axis=0),
            )
        for a in ["M0", "M1", "M3", "M6"]:
            for ds in SPECS:
                for e in [2, 3]:
                    row(
                        "head",
                        ds,
                        f"{a} v{e} warm minus source",
                        vector(a, ds, e) - vector(a, ds, e, head="source"),
                    )
            row(
                "memory",
                "cub",
                a + " replay minus no replay, original head",
                vector(a, head="source") - vector(a, mode="incremental-no-replay", head="source"),
            )
        z = vector("M6", head="source") - vector("M3", head="source")
        z -= vector("M6", mode="incremental-no-replay", head="source") - vector(
            "M3", mode="incremental-no-replay", head="source"
        )
        row("memory", "cub", "(M6-M3) replay minus no replay, original head", z)
        for a in ["M6", "M1"]:
            for w in [1024, 4096]:
                row("K", "cub", f"{a} W{w} K205 minus 10%", vector(a, w=w, k=205) - vector(a, w=w))
                row(
                    "width",
                    "cub",
                    f"{a} W{w} minus W2048 at K205",
                    vector(a, w=w, k=205) - vector(a),
                )
        for w in [512, 1024, 4096]:
            row(
                "width",
                "cub",
                f"(M6-M3) W{w} minus W2048 at 10%",
                vector("M6", w=w) - vector("M3", w=w) - vector("M6") + vector("M3"),
            )
    write(T / "effects.csv", out)
    primary = []
    for ref, field in [("M1", "top1"), ("M3", "mutual")]:
        z = vector("M6") - vector(ref)
        avg = float(z.mean())
        se = float(z.std(ddof=1)) / math.sqrt(5)
        a = abs(avg) / math.sqrt(avg * avg + 4 * se * se) if (avg or se) else 0.0
        primary.append(
            dict(
                metric=field,
                contrast="M6-" + ref,
                mean=avg,
                low=avg - 2.776445105 * se,
                high=avg + 2.776445105 * se,
                p_two_sided_df4=(1 - a) ** 2 * (1 + 0.5 * a),
                scope="exploratory CUB, selected model",
            )
        )
    running = 0.0
    for i, q in enumerate(sorted(primary, key=lambda x: x["p_two_sided_df4"])):
        running = max(running, min(1.0, (2 - i) * q["p_two_sided_df4"]))
        q["p_holm"] = running
    write(T / "primary.csv", primary)
