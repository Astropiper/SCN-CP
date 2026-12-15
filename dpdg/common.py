from .data import *
from .models import *
from scn_cp.features import FeatureCache
from scn_cp.replay import ReplayBuffer
from types import SimpleNamespace as NS
import os, time, gc, collections, copy, argparse

V = RUN
D = torch.device("cuda")
torch.set_num_threads(4)


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def atomic(f, obj):
    temp = f.with_suffix(".writing")
    save(temp, obj)
    os.replace(temp, f)


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def path_cache(ds, enc):
    return V / "02_features" / ds / enc


def readcsv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def spec(job):
    v = job["variant"]
    seed = int(job["seed"])
    _, k, _, _, base, inc = SPECS[job["dataset"]]
    joint = v.startswith("joint-")
    simple = v in ("joint-cls-linear", "joint-cls-mlp")
    source = (
        "cls-only"
        if simple or v.startswith("cls-only")
        else "patch-mean"
        if v.startswith("patch-mean")
        else "full"
        if v.startswith("cls-patch")
        else "patch-only"
    )
    width = int(v[1:].split("-")[0]) if v.startswith("w") else 2048
    frac = (
        205 / width
        if v.endswith("k205")
        else int(v.split("-")[-1][:-3]) / 100
        if v.endswith("pct")
        else 0.1
    )
    replay = (
        0 if joint or "no-replay" in v else int(v.split("perclass")[0]) if "perclass" in v else 5
    )
    return dict(
        seed=seed,
        base_classes=k if joint else base,
        classes_per_stage=inc,
        epochs=10,
        incremental_epochs=12 if v.startswith("equal-steps") else 10,
        per_class=replay,
        freeze=v.startswith("frozen-random"),
        family=v.split("-")[-1] if simple else "bird",
        model_args=dict(
            num_classes=k,
            feature_dim=768,
            descriptor_dim=128,
            local_queries=4,
            descriptor_source=source,
            dg_width=width,
            active_fraction=frac,
            dg="dg" in v,
        ),
    )


def protocol(cache, c):
    return make_protocol(
        cache.labels,
        cache.is_train,
        c["base_classes"],
        c["classes_per_stage"],
        0.2,
        c["seed"],
        cache.validation,
    )


def split_check(cache, p, j):
    ref = read(OUT / "splits" / j["dataset"] / ("seed-" + j["seed"] + ".json"))
    assert p.class_order.tolist() == sum(ref["stages"], [])
    if len(p.stages) > 1:
        assert [a.tolist() for a in p.stages] == ref["stages"]
    for k, ids in ref["image_ids"].items():
        assert cache.image_ids[getattr(p, k + "_indices")].tolist() == ids


def jobs():
    jobs = []
    for i, x in enumerate(readcsv(ROOT / "config/matrix.csv"), 1):
        arm = x["编号"]
        w = int(x["总宽度"])
        seed = int(x["种子"])
        ds = x["数据集"]
        enc = x["编码器"]
        mode = x["协议"]
        k = w if arm in ("M0", "M3") else int(x["竞争保留数"])
        tag = int(x["批次"][0])
        nc = SPECS[ds][1]
        sub = f"{tag}/{ds}/{enc[:6]}/{mode}/w{w}_k{k}/{arm}/s{seed}"
        j = NS(
            i=i,
            row=x,
            tag=tag,
            ds=ds,
            enc=enc,
            s=seed,
            arm=arm,
            w=w,
            k=k,
            mode=mode,
            n=nc,
            d=V / "results" / sub,
            train=True,
            refit=False,
            replay=mode == "replay",
        )
        c = spec(
            dict(dataset=ds, seed=seed, variant=mode + ("-dg" if arm in ("M1", "M6") else "-dense"))
        )
        c["model_args"].update(dg_width=w, active_fraction=205 / w if tag == 5 else 0.1)
        assert (
            (k == round(w * c["model_args"]["active_fraction"])) if arm in ("M1", "M6") else k == w
        )
        assert c["per_class"] * nc == int(x["末阶段回放条数"])
        assert int(x["分类头续训步数"]) == (5 * math.ceil(5 * nc / 32) if j.replay else 0)
        j.c = c
        jobs.append(j)
    assert len(set(j.d for j in jobs)) == len(jobs) == 320

    return jobs


def model(j):
    return build(j.arm, j.n, j.w, j.k, j.s).to(D)


def bank_check(ds, enc):
    d = path_cache(ds, enc)
    b = FeatureCache(d)
    meta = b.metadata
    ready = read(d / "READY.json")
    assert (
        meta["index_sha256"]
        == digest(OUT / (ds + ".csv"))
        == read(OUT / (ds + ".json"))["index_sha256"]
    )
    assert meta["weights_sha256"] == read(ROOT / "config" / (enc[:6] + ".json"))["sha256"]
    assert (
        meta["dataset"] == ds
        and meta["backbone"] == enc
        and ready["shape"] == [len(b.labels), 257, 768]
    )
    assert meta["preprocess"]["center_crop"] == (224 if enc == "dinov2-b14" else 256)
    assert digest(d / "tokens.npy") == ready["sha256"]
    rows = readcsv(OUT / (ds + ".csv"))
    assert [int(a["image_id"]) for a in rows] == b.image_ids.tolist()
    assert [int(a["label_zero_based"]) for a in rows] == b.labels.tolist()
    assert len(set(b.image_ids)) == len(rows)
    for s in SEEDS:
        c = spec(dict(variant="replay-dg", seed=s, dataset=ds))
        p = protocol(b, c)
        split_check(b, p, dict(dataset=ds, seed=str(s)))
        assert np.array_equal(
            np.sort(np.r_[p.train_indices, p.validation_indices, p.test_indices]),
            np.arange(len(rows)),
        )
        assert np.bincount(b.labels[p.train_indices], minlength=SPECS[ds][1]).min() >= 5
    (V / "checks").mkdir(exist_ok=True)
    atomic(
        V / "checks" / f"{ds}_{enc}.json",
        dict(checked=time.ctime(), cache=ready, meta=meta, seeds=SEEDS),
    )
    return b


def sethead(m, f):
    h = torch.load(f, map_location="cpu", weights_only=True)
    with torch.no_grad():
        m.class_weights.copy_(h["class_weights"])


TRAIN_FILES = {
    "dpdg/train.py",
    "dpdg/common.py",
    "dpdg/models.py",
    "dpdg/data.py",
    "dpdg/cache.py",
    "scn_cp/model.py",
    "scn_cp/protocol.py",
    "scn_cp/replay.py",
    "scn_cp/features.py",
}


def complete(j):
    f = j.d / "DONE.json"
    if not f.exists():
        return False
    record = read(f)
    config = read(j.d / "config.json")
    assert record["id"] == j.i and config["row"] == j.row
    if "features" in config:
        ready = path_cache(j.ds, j.enc) / "READY.json"
        if not ready.exists() or read(ready)["sha256"] != config["features"]:
            raise RuntimeError(
                f"Missing or different feature cache for {j.d}. Use a fresh work directory."
            )
    if "code" in config:
        for name, checksum in config["code"].items():
            if name.startswith(("dpdg/", "scn_cp/")) and (ROOT / name).suffix == ".py":
                # Resolve only known source module names; never read paths from external results.
                if name in TRAIN_FILES and digest(ROOT / name) != checksum:
                    raise RuntimeError(
                        f"Training module changed: {name}. Use a fresh work directory."
                    )
    for k, h in record["sha256"].items():
        assert digest(j.d / k) == h, (j.i, k)
    return True
