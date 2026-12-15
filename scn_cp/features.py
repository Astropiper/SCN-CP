"""Build and read the frozen DINOv2 feature cache for CUB-200-2011."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .runtime import resolve_device


FORMAT_VERSION = 1
DINOV2_REPO = "facebookresearch/dinov2:b8931f7bf91576930313be2c6d6af376033b35f0"
BACKBONE = "dinov2_vitb14"
DINOV2_WEIGHTS = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
IMAGE_SIZE = 224
RESIZE_SIZE = 256
PATCH_SIZE = 14
NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
FEATURE_DIM = 768
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FeatureCache:
    """A memory-mapped feature bank whose row order matches its index arrays."""

    def __init__(self, path: str | Path):
        path = Path(path).expanduser()
        self.metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if (
            not isinstance(self.metadata, dict)
            or self.metadata.get("format_version") != FORMAT_VERSION
        ):
            raise ValueError(f"Unsupported feature cache format in {path}")
        names = self.metadata.get("class_names")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(name, str) for name in names)
        ):
            raise ValueError("Cache metadata must list the class names")
        if len(set(names)) != len(names):
            raise ValueError("Cache class names must be unique")
        self.class_names = tuple(names)
        self._tokens = np.load(path / "tokens.npy", mmap_mode="r", allow_pickle=False)
        if self._tokens.ndim != 3 or self._tokens.dtype != np.float16:
            raise ValueError("Expected FP16 tokens with shape [N, 1 + num_patches, feature_dim]")
        num_rows, token_count, self.feature_dim = self._tokens.shape
        self.num_patches = token_count - 1
        if min(num_rows, self.num_patches, self.feature_dim) <= 0:
            raise ValueError("Cache must contain rows, patch tokens, and feature dimensions")

        self.labels = self._load_index(path / "labels.npy", num_rows, np.int64)
        self.is_train = self._load_index(path / "is_train.npy", num_rows, np.bool_)
        self.validation = None
        if self.metadata.get("official_validation"):
            self.validation = self._load_index(path / "validation.npy", num_rows, np.bool_)
        self.image_ids = self._load_index(path / "image_ids.npy", num_rows, np.int64)
        if not np.array_equal(np.unique(self.labels), np.arange(len(self.class_names))):
            raise ValueError("Cache must contain labels for all classes in its class list")
        if len(np.unique(self.image_ids)) != num_rows:
            raise ValueError("Cache image IDs must be unique")

    @staticmethod
    def _load_index(path: Path, size: int, dtype: type) -> np.ndarray:
        array = np.load(path, allow_pickle=False)
        if array.shape != (size,) or array.dtype != dtype:
            raise ValueError(f"Invalid shape or dtype for cache index {path}")
        array.flags.writeable = False
        return array

    def read(self, indices: Sequence[int] | np.ndarray) -> torch.Tensor:
        """Read selected rows into a CPU tensor independent of the mapped file."""
        rows = np.asarray(indices)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise ValueError("Feature rows must be a one-dimensional integer sequence")
        if rows.size and (rows.min() < 0 or rows.max() >= len(self.labels)):
            raise IndexError("Feature row is outside the cache")
        # Integer array indexing copies the mapped rows into writable RAM.
        return torch.from_numpy(self._tokens[rows.astype(np.intp, copy=False)])


@dataclass(frozen=True)
class _CubIndex:
    paths: tuple[Path, ...]
    labels: np.ndarray
    is_train: np.ndarray
    image_ids: np.ndarray
    class_names: tuple[str, ...]
    validation: np.ndarray | None = None


def _read_cub_table(path: Path) -> dict[int, str]:
    records: dict[int, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed CUB record in {path}, line {line_number}")
        key = int(fields[0])
        if key in records:
            raise ValueError(f"Duplicate CUB ID {key} in {path}")
        records[key] = fields[1].strip()
    if not records:
        raise ValueError(f"Empty CUB table: {path}")
    return records


def _read_cub_index(root: Path) -> _CubIndex:
    if not (root / "images.txt").is_file() and (root / "CUB_200_2011").is_dir():
        root = root / "CUB_200_2011"
    paths_by_id = _read_cub_table(root / "images.txt")
    labels_by_id = _read_cub_table(root / "image_class_labels.txt")
    splits_by_id = _read_cub_table(root / "train_test_split.txt")
    classes_by_id = _read_cub_table(root / "classes.txt")
    if paths_by_id.keys() != labels_by_id.keys() or paths_by_id.keys() != splits_by_id.keys():
        raise ValueError("CUB metadata tables disagree on the set of image IDs")
    class_ids = sorted(classes_by_id)
    label_index = {class_id: index for index, class_id in enumerate(class_ids)}
    image_ids = sorted(paths_by_id)
    paths = []
    labels = []
    is_train = []
    for image_id in image_ids:
        relative = Path(paths_by_id[image_id])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid relative path for CUB image {image_id}: {relative}")
        image_path = root / "images" / relative
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing CUB image {image_id}: {image_path}")
        class_id = int(labels_by_id[image_id])
        split = splits_by_id[image_id]
        if class_id not in label_index or split not in {"0", "1"}:
            raise ValueError(f"Invalid class or train/test split for CUB image {image_id}")
        paths.append(image_path)
        labels.append(label_index[class_id])
        is_train.append(split == "1")
    return _CubIndex(
        tuple(paths),
        np.asarray(labels, dtype=np.int64),
        np.asarray(is_train, dtype=np.bool_),
        np.asarray(image_ids, dtype=np.int64),
        tuple(classes_by_id[class_id] for class_id in class_ids),
    )


def _preprocess(path: Path, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        shorter_edge = min(width, height)
        resized = (width * RESIZE_SIZE // shorter_edge, height * RESIZE_SIZE // shorter_edge)
        image = image.resize(resized, Image.Resampling.BICUBIC)
        left = round((image.width - IMAGE_SIZE) / 2)
        top = round((image.height - IMAGE_SIZE) / 2)
        image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        rgb = np.array(image, dtype=np.uint8)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
    return tensor.sub_(mean).div_(std)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_backbone(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, dict]:
    local_repo = args.dinov2_repo
    weights = args.weights
    if weights is not None:
        weights = weights.expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"Missing DINOv2 weights: {weights}")
    if local_repo is None:
        model = torch.hub.load(
            DINOV2_REPO, BACKBONE, pretrained=False, trust_repo=True, skip_validation=True
        )
        source = DINOV2_REPO
    else:
        local_repo = local_repo.expanduser().resolve()
        if not (local_repo / "hubconf.py").is_file():
            raise FileNotFoundError(f"Expected a DINOv2 checkout with hubconf.py in {local_repo}")
        model = torch.hub.load(str(local_repo), BACKBONE, source="local", pretrained=False)
        source = str(local_repo)
    metadata = {"backbone": BACKBONE, "backbone_repo": source, "weights": DINOV2_WEIGHTS}
    if weights is None:
        state_dict = torch.hub.load_state_dict_from_url(
            DINOV2_WEIGHTS, map_location="cpu", weights_only=True
        )
    else:
        state_dict = torch.load(weights, map_location="cpu", weights_only=True)
        metadata["weights"] = weights.name
        metadata["weights_sha256"] = _hash_file(weights)
    model.load_state_dict(state_dict)
    model.requires_grad_(False)
    return model.eval().to(device), metadata


def _write_tokens(
    paths: tuple[Path, ...],
    model: torch.nn.Module,
    target: Path,
    device: torch.device,
    batch_size: int,
) -> None:
    shape = (len(paths), 1 + NUM_PATCHES, FEATURE_DIM)
    tokens = np.lib.format.open_memmap(target, mode="w+", dtype=np.float16, shape=shape)
    mean = torch.tensor(IMAGENET_MEAN).reshape(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(3, 1, 1)
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            end = min(start + batch_size, len(paths))
            images = torch.stack([_preprocess(path, mean, std) for path in paths[start:end]])
            features = model.forward_features(images.to(device))
            matrix = torch.cat(
                (features["x_norm_clstoken"].unsqueeze(1), features["x_norm_patchtokens"]), dim=1
            )
            if matrix.shape != (end - start, *shape[1:]):
                raise ValueError(f"Unexpected DINOv2 feature shape: {tuple(matrix.shape)}")
            tokens[start:end] = matrix.to(device="cpu", dtype=torch.float16).numpy()
            if (start // batch_size) % 50 == 0 or end == len(paths):
                print(f"Encoded {end}/{len(paths)} images", flush=True)
    tokens.flush()


def _cache_command(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    target = args.cache.expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Feature cache already exists: {target}")
    from .datasets import read_index

    index = read_index(args.dataset, args.cub_root.expanduser())
    device = resolve_device(args.device)
    model, model_metadata = _load_backbone(args, device)
    metadata = {
        "format_version": FORMAT_VERSION,
        "dataset": {"cub": "CUB-200-2011", "pets": "Oxford-IIIT Pet", "flowers": "Flowers-102"}[
            args.dataset
        ],
        "class_names": index.class_names,
        **model_metadata,
        "preprocess": {
            "resize_short_edge": RESIZE_SIZE,
            "resize_filter": "bicubic",
            "center_crop": IMAGE_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as staging:
        cache = Path(staging) / "cache"
        cache.mkdir()
        _write_tokens(index.paths, model, cache / "tokens.npy", device, args.batch_size)
        np.save(cache / "labels.npy", index.labels, allow_pickle=False)
        np.save(cache / "is_train.npy", index.is_train, allow_pickle=False)
        if index.validation is not None:
            metadata["official_validation"] = True
            np.save(cache / "validation.npy", index.validation, allow_pickle=False)
        np.save(cache / "image_ids.npy", index.image_ids, allow_pickle=False)
        (cache / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        FeatureCache(cache)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Feature cache already exists: {target}")
        cache.rename(target)
    print(f"Saved feature cache to {target}", flush=True)


def add_cache_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=("cub", "pets", "flowers"), default="cub")
    parser.add_argument(
        "--cub-root", "--data-root", required=True, type=Path, help="Extracted dataset"
    )
    parser.add_argument(
        "--cache", required=True, type=Path, help="Output directory for frozen features"
    )
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, mps, cuda, or a specific CUDA device"
    )
    parser.add_argument(
        "--batch-size", default=16, type=int, help="Number of images encoded per batch"
    )
    parser.add_argument("--dinov2-repo", type=Path, help="Optional local DINOv2 checkout")
    parser.add_argument("--weights", type=Path, help="Optional local DINOv2 ViT-B/14 state dict")
    parser.set_defaults(handler=_cache_command)
