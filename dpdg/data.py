"""Validate supplied image lists, pixels and class splits. No training."""
import csv, hashlib, json, sys, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scn_cp.datasets import read_index
from scn_cp.features import _CubIndex
from scn_cp.protocol import make_protocol

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work"
OUT = RUN / "01_audit"
OUT.mkdir(exist_ok=True, parents=True)
SEEDS = [3101, 3109, 3119, 3121, 3137]
SPECS = {
    "cub": ("CUB_200_2011", 200, 5994, 5794, 100, 10),
    "pets": ("pets", 37, 3680, 3669, 17, 5),
    "flowers": ("flowers", 102, 2040, 6149, 52, 10),
    "aircraft": ("aircraft/fgvc-aircraft-2013b/data", 100, 6667, 3333, 50, 10),
    "cars": ("cars/stanford_cars", 196, 8144, 8041, 98, 14),
}


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def digest(path, alg="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, alg).hexdigest()


def load_index(name):
    folder = ROOT / "data" / SPECS[name][0]
    if name in ("cub", "pets", "flowers"):
        return read_index(name, folder)
    paths, labels, flags, val, boxes = [], [], [], [], []
    if name == "aircraft":
        names = (folder / "variants.txt").read_text(encoding="utf-8").splitlines()
        bbox = {
            row.split()[0]: list(map(int, row.split()[1:]))
            for row in (folder / "images_box.txt").read_text(encoding="utf-8").splitlines()
        }
        for split in ["train", "val", "test"]:
            for row in (
                (folder / f"images_variant_{split}.txt").read_text(encoding="utf-8").splitlines()
            ):
                key, label = row.split(" ", 1)
                assert key.isdigit()
                paths.append(folder / "images" / f"{key}.jpg")
                labels.append(names.index(label.strip()))
                flags.append(split != "test")
                val.append(split == "val")
                boxes.append(bbox[key])
        assert sum(val) == 3333 and len(bbox) == 10000
    else:
        from .cars import load_cars

        names, paths, labels, flags, boxes = load_cars(folder)
    assert len(boxes) == len(paths) and np.asarray(boxes).shape == (len(paths), 4)
    np.save(OUT / f"{name}_bbox_xyxy.npy", np.array(boxes, dtype=np.int32))
    return _CubIndex(
        tuple(paths),
        np.asarray(labels),
        np.asarray(flags),
        np.arange(1, len(labels) + 1),
        tuple(names),
        np.asarray(val) if val else None,
    )


def decode_bytes(raw):
    with Image.open(io.BytesIO(raw)) as im:
        im.convert("RGB").load()
        return im.width, im.height, hashlib.sha256(raw).hexdigest()


def decode(p):
    return decode_bytes(p.read_bytes())


def audit(name, archive_info=None):
    folder, k, tr, te, base, inc = SPECS[name]
    idx = load_index(name)
    n = tr + te
    assert len(idx.paths) == len(set(idx.paths)) == len(set(idx.image_ids)) == n
    assert idx.is_train.sum() == tr and len(set(idx.class_names)) == k
    result = dict(
        name=name,
        root="data/" + folder,
        classes=k,
        images=n,
        trainval=tr,
        test=te,
        base=base,
        increment=inc,
    )
    if name == "cub":
        cub = ROOT / "data" / folder
        pts = np.loadtxt(cub / "parts/part_locs.txt")
        boxes = np.loadtxt(cub / "bounding_boxes.txt")
        assert pts.shape == (n * 15, 5) and boxes.shape == (n, 5)
        assert np.array_equal(pts[:, 0], np.repeat(idx.image_ids, 15)) and np.array_equal(
            pts[:, 1], np.tile(np.arange(1, 16), n)
        )
        assert np.array_equal(boxes[:, 0], idx.image_ids) and np.all(boxes[:, 3:] > 0)
        result.update(boxes=n, part_rows=len(pts), visible=int(pts[:, 4].sum()))
    for seed in SEEDS:
        p = make_protocol(idx.labels, idx.is_train, base, inc, 0.2, seed, idx.validation)
        split = [p.train_indices, p.validation_indices, p.test_indices]
        assert np.array_equal(np.sort(np.concatenate(split)), np.arange(n))
        assert all(len(np.unique(idx.labels[s])) == k for s in split)
        target = OUT / "splits" / name
        target.mkdir(parents=True, exist_ok=True)
        save(
            target / f"seed-{seed}.json",
            dict(
                seed=seed,
                stages=[s.tolist() for s in p.stages],
                image_ids={
                    key: idx.image_ids[s].tolist()
                    for key, s in zip(["train", "validation", "test"], split)
                },
            ),
        )
    result["sizes"] = list(map(len, split))
    print("decoding", name, result["sizes"], flush=True)
    if archive_info is None:
        with ThreadPoolExecutor(6) as pool:
            info = list(pool.map(decode, idx.paths))
        result["decoded_from"] = "directory"
    else:
        assert len(archive_info) == n
        info = [archive_info[p] for p in idx.paths]
        result["decoded_from"] = "downloaded archive"
    a = {h for (_, _, h), flag in zip(info, idx.is_train) if flag}
    b = {h for (_, _, h), flag in zip(info, idx.is_train) if not flag}
    index = OUT / f"{name}.csv"
    with index.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "image_id",
                "file",
                "label_zero_based",
                "class_name",
                "source_split",
                "width",
                "height",
                "sha256",
            ]
        )
        for i, path in enumerate(idx.paths):
            split = (
                "test"
                if not idx.is_train[i]
                else (
                    "trainval"
                    if idx.validation is None
                    else ("validation" if idx.validation[i] else "train")
                )
            )
            w.writerow(
                [
                    idx.image_ids[i],
                    path.relative_to(ROOT).as_posix(),
                    idx.labels[i],
                    idx.class_names[idx.labels[i]],
                    split,
                    *info[i],
                ]
            )
    result.update(
        decoded=len(info), trainval_test_shared_sha256=sorted(a & b), index_sha256=digest(index)
    )
    save(OUT / f"{name}.json", result)
    print("ok", name, len(info), "overlap hashes:", len(a & b), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        audit(name)
