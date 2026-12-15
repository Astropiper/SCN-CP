from .common import *
from scn_cp.metrics import _hard_pairs
from functools import lru_cache
import statistics

T = V / "tables"


def write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


@lru_cache(None)
def pairs(ds, enc, s):
    d = V / "checks" / f"pairs_{ds}_{enc}_{s}.json"
    cache_dir = path_cache(ds, enc)
    if not (cache_dir / "READY.json").exists():
        raise SystemExit(f"Missing bank. First run: python -m dpdg.cache {ds} {enc}")
    current = read(cache_dir / "READY.json")["sha256"]
    d = d.with_name(f"{d.stem}_{current[:16]}.json")
    if not d.exists():
        b = FeatureCache(cache_dir)
        p = protocol(b, spec(dict(dataset=ds, seed=s, variant="replay-dg")))
        a, c, _ = _hard_pairs(b, p.validation_indices, 32, 25, "patch-mean")
        xy = np.stack([a, c], 1).tolist()
        assert len(set(map(tuple, xy))) == 25
        atomic(d, xy)
    return read(d)


def pair_eval(L, y, order, ps):
    cols = np.argsort(order)
    g = L.argmax(1)
    stats = []
    for a, b in ps:
        x, z = cols[a], cols[b]
        ix = (y == x) | (y == z)
        pos = y[ix] == x
        delta = L[ix, x] - L[ix, z]
        pred = (delta > 0) | ((delta == 0) & (x < z))
        rank = delta[pos, None] - delta[~pos]
        stats.append(
            [
                100 * (pred != pos).mean(),
                50 * ((g[y == x] == z).mean() + (g[y == z] == x).mean()),
                100 * ((rank > 0).mean() + 0.5 * (rank == 0).mean()),
                np.where(pos, delta, -delta).mean(),
                50 * ((g[y == x] != x).mean() + (g[y == z] != z).mean()),
            ]
        )
    return dict(
        zip(
            ["pair_err", "mutual", "auc", "margin", "hard_all_error"], map(float, np.mean(stats, 0))
        )
    )


dups = collections.defaultdict(set)


def duplicates():
    for ds in SPECS:
        path = OUT / (ds + ".csv")
        if not path.exists():
            continue
        rows = readcsv(path)
        non_test = {a["sha256"] for a in rows if a["source_split"] != "test"}
        for s in SEEDS:
            dups[ds, s] = {
                int(a["image_id"])
                for a in rows
                if a["source_split"] == "test" and a["sha256"] in non_test
            }


def _forgetting(stages: list[dict]) -> float | None:
    final = stages[-1]
    drops = []
    for column in range(final["first_new_column"]):
        current = final["class_accuracy"][column]
        earlier = [
            stage["class_accuracy"][column]
            for stage in stages[:-1]
            if column < len(stage["class_accuracy"]) and stage["class_accuracy"][column] is not None
        ]
        if current is not None and earlier:
            drops.append(max(earlier) - current)
    return sum(drops) / len(drops) if drops else None


def npz(f):
    with np.load(f) as a:
        return {k: a[k] for k in a.files}


def metric(j, tag, history, done):
    a = npz(j.d / f"{tag}_test.npz")
    val = npz(j.d / f"{tag}_val.npz")
    y = a["truth"]
    z = a["main"]
    g = z.argmax(1)
    hit = g == y
    assert done["final" if tag == "warm" else "source"]["test"] == hit.mean()
    assert (
        np.array_equal(a["class_order"], val["class_order"])
        and not np.intersect1d(a["image_ids"], val["image_ids"]).size
    )
    ids = read(OUT / "splits" / j.ds / f"seed-{j.s}.json")
    assert (
        a["image_ids"].tolist() == ids["image_ids"]["test"]
        and val["image_ids"].tolist() == ids["image_ids"]["validation"]
    )
    assert a["class_order"].tolist() == sum(ids["stages"], [])
    keep = ~np.isin(a["image_ids"], list(dups[j.ds, j.s]))
    old = history[-1]["first_new_column"]
    prev = y < old
    last = copy.copy(history[-1])
    last["class_accuracy"] = (
        np.bincount(y[hit], minlength=j.n) / np.bincount(y, minlength=j.n)
    ).tolist()
    fog = _forgetting(history[:-1] + [last])
    main = pairs(j.ds, "dinov2-b14", j.s)
    hard = pair_eval(z, y, a["class_order"], main)
    native = (
        pair_eval(z, y, a["class_order"], pairs(j.ds, j.enc, j.s))
        if j.enc != "dinov2-b14"
        else hard
    )
    union = None
    if j.ds == "cub":
        ps = sorted({tuple(pair) for s in SEEDS for pair in pairs("cub", "dinov2-b14", s)})
        if len(ps) != 85:
            import warnings

            warnings.warn(f"Found {len(ps)} CUB pairs across the five seeds, reference has 85.")
        union = pair_eval(z, y, a["class_order"], ps)
    a1 = 100 * float(hit.mean())
    return dict(
        id=j.i,
        batch=j.tag,
        dataset=j.ds,
        encoder=j.enc,
        protocol=j.mode,
        arm=j.arm,
        width=j.w,
        k=j.k,
        head=tag,
        seed=j.s,
        top1=a1,
        old=float(hit[prev].mean() * 100) if old else None,
        new=float(hit[~prev].mean() * 100) if old else None,
        forgetting=100 * fog if old else None,
        validation=float(100 * (val["main"].argmax(1) == val["truth"]).mean()),
        **hard,
        native_pair_err=native["pair_err"],
        native_mutual=native["mutual"],
        union_err=union["pair_err"] if union else None,
        union_mutual=union["mutual"] if union else None,
        clean_top1=100 * float(hit[keep].mean()),
        excluded=int((~keep).sum()),
        errors=int((~hit).sum()),
        test_n=len(y),
        stages=len(history),
        parameters=int(j.row["可训练参数"]),
        steps=done["steps"] - (int(j.row["分类头续训步数"]) if tag == "source" else 0),
    )


def summarize(rows):
    groups = collections.defaultdict(list)
    keys = ["batch", "dataset", "encoder", "protocol", "arm", "width", "k", "head"]
    for x in rows:
        groups[tuple(x[k] for k in keys)].append(x)
    out = []
    diff = []
    for key, grp in groups.items():
        assert sorted(x["seed"] for x in grp) == SEEDS
        desc = dict(zip(keys, key))
        metrics = [k for k in list(grp[0])[10:24] if grp[0][k] != None]
        est = {}
        for m in metrics:
            a = [x[m] for x in grp]
            est[m] = statistics.mean(a)
            est[m + "_sd"] = statistics.stdev(a)
        out.append({**desc, **est})
        if desc["arm"] != "M6":
            continue
        for ct in ["M0", "M1", "M3"]:
            bb, ds, enc, mode, arm, w, k, head = key
            target = (
                4 if bb == 5 and ct != "M1" else bb,
                ds,
                enc,
                mode,
                ct,
                w,
                k if ct == "M1" else w,
                head,
            )
            refs = {x["seed"]: x for x in groups[target]}
            assert len(refs) == 5, target
            for m in metrics:
                ds0 = {x["seed"]: x[m] - refs[x["seed"]][m] for x in grp}
                avg = statistics.mean(ds0.values())
                half = 2.776445105 * statistics.stdev(ds0.values()) / math.sqrt(5)
                sign = (
                    -1
                    if m
                    in (
                        "pair_err",
                        "mutual",
                        "forgetting",
                        "hard_all_error",
                        "union_err",
                        "union_mutual",
                        "native_mutual",
                        "native_pair_err",
                    )
                    else 1
                )
                diff.append(
                    dict(
                        **desc,
                        reference=ct,
                        metric=m,
                        mean=avg,
                        low=avg - half,
                        high=avg + half,
                        better=sum(a * sign > 0 for a in ds0.values()),
                        **{f"s{s}": ds0[s] for s in SEEDS},
                    )
                )
    for key in set().union(*[x.keys() for x in out]):
        for x in out:
            x.setdefault(key, None)
    write(T / "summary.csv", out)
    write(T / "paired.csv", diff)
    return out, diff


def main():
    T.mkdir(exist_ok=True)
    duplicates()
    parser = argparse.ArgumentParser(description="Score the full 320-job matrix or completed rows.")
    parser.add_argument("--partial", action="store_true", help="Score completed runs only")
    if parser.parse_args().partial:
        rows = []
        for j in jobs():
            if complete(j):
                for head in ["source", "warm"] if j.replay else ["source"]:
                    rows.append(metric(j, head, read(j.d / "stages.json"), read(j.d / "DONE.json")))
        if not rows:
            raise SystemExit("No completed runs")
        write(T / "partial.csv", rows)
        print("Rows", len(rows))
        return
    jj = jobs()
    data = []
    hist = []
    checks = {}
    audit = []
    for j in jj:
        if not complete(j):
            raise SystemExit(
                f"Job {j.i} missing. Use --partial or python -m dpdg.reproduce --score-only."
            )
        record = read(j.d / "DONE.json")
        au = read(j.d / "audit.json")
        k = (j.ds, j.enc, j.mode, j.s)
        assert checks.setdefault(k, au) == au
        assert read(j.d / "config.json")["row"] == j.row
        audit.append(
            dict(
                id=j.i,
                seed=j.s,
                arm=j.arm,
                replay=len(au["final_replay_image_ids"]),
                regular=au["regular"],
                memory=au["memory_order"],
                train_steps=au["train_steps"],
                head_steps=au["head_steps"],
                draws=au["train_draws"],
                replay_draws=au["replay_draws"],
                directory=j.d.relative_to(V).as_posix(),
            )
        )
        st = read(j.d / "stages.json")
        for t in st:
            hist.append(
                dict(
                    id=j.i,
                    arm=j.arm,
                    dataset=j.ds,
                    encoder=j.enc,
                    seed=j.s,
                    stage=t["stage"],
                    old=t["first_new_column"],
                    seen=len(t["class_accuracy"]),
                    accuracy=100 * t["accuracy"],
                )
            )
        for head in ["source", "warm"] if j.replay else ["source"]:
            data.append(metric(j, head, st, record))
        if j.i % 20 == 0:
            print("checked", j.i, flush=True)
    for (ds, enc, mode, s), au in checks.items():
        if enc == "dinov3-b16":
            alt = checks[ds, "dinov2-b14", mode, s]
            for k in ["regular", "final_replay_image_ids", "train_steps", "head_steps"]:
                assert au[k] == alt[k]
    write(T / "by_seed.csv", data)
    write(T / "audit.csv", audit)
    write(T / "stages.csv", hist)
    out, diff = summarize(data)
    assert len(data) == 600 and len(out) == 120
    print("AUDIT PASSED", len(out), len(diff), flush=True)


if __name__ == "__main__":
    main()
