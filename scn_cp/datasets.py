"""Adapters for official image lists. Trainval includes any fixed validation rows."""
from pathlib import Path
import numpy as np
from .features import _CubIndex, _read_cub_index


def _pets(root: Path) -> _CubIndex:
    paths, labels, train, names = [], [], [], {}
    for split in ("trainval", "test"):
        table = root / "annotations" / f"{split}.txt"
        for row in table.read_text(encoding="utf8").splitlines():
            if not row or row.startswith("#"):
                continue
            stem, cls, _, _ = row.split()
            name, number = stem.rsplit("_", 1)
            label = int(cls) - 1
            if not number.isdecimal() or not name.replace("_", "").isalpha():
                raise ValueError(f"Invalid pet ID: {stem}")
            if names.setdefault(label, name) != name:
                raise ValueError(f"Inconsistent pet breed: {row}")
            paths.append(root / "images" / f"{stem}.jpg")
            labels.append(label)
            train.append(split == "trainval")
    if set(names) != set(range(37)) or len(set(names.values())) != 37:
        raise ValueError("Expected 37 unique Pet breeds")
    return _CubIndex(
        tuple(paths),
        np.array(labels, dtype=np.int64),
        np.array(train),
        np.arange(1, len(labels) + 1),
        tuple(names[i] for i in range(37)),
    )


def _flowers(root: Path) -> _CubIndex:
    from scipy.io import loadmat

    labels = loadmat(root / "imagelabels.mat")["labels"].ravel().astype(np.int64) - 1
    ids = np.arange(1, len(labels) + 1)
    split = loadmat(root / "setid.mat")
    tr, val, te = (split[k].ravel() for k in ("trnid", "valid", "tstid"))
    if (len(tr), len(val), len(te)) != (1020, 1020, 6149) or not np.array_equal(
        np.sort(np.concatenate([tr, val, te])), ids
    ):
        raise ValueError("Invalid or overlapping Flowers split")
    paths = tuple(root / "jpg" / f"image_{i:05d}.jpg" for i in ids)
    return _CubIndex(
        paths,
        labels,
        ~np.isin(ids, te),
        ids,
        tuple(f"flower_{i:03d}" for i in range(1, 103)),
        np.isin(ids, val),
    )


def read_index(dataset: str, root: Path) -> _CubIndex:
    if dataset == "cub":
        return _read_cub_index(root)
    reader, counts = {"pets": (_pets, (3680, 3669)), "flowers": (_flowers, (2040, 6149))}[dataset]
    idx = reader(root)
    if (idx.is_train.sum(), (~idx.is_train).sum()) != counts or len(set(idx.paths)) != sum(counts):
        raise ValueError(f"Duplicate IDs or incorrect image counts for {dataset}")
    for mask in (idx.is_train, ~idx.is_train):
        if not np.array_equal(np.unique(idx.labels[mask]), np.arange(len(idx.class_names))):
            raise ValueError(f"Missing or invalid {dataset} class")
    for path in idx.paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return idx
