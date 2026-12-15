"""Build fresh token banks from checked image bytes. No training or network."""
from .data import *

from scn_cp.features import FeatureCache, _load_backbone, IMAGENET_MEAN, IMAGENET_STD
import torch, tarfile, argparse, time, os
from collections import deque


def get_json(p):
    return json.loads(p.read_text(encoding="utf8"))


def rgb(blob, n):
    with Image.open(io.BytesIO(blob)) as src:
        im = src.convert("RGB")
        w, h = im.size
        scale = round(n * 256 / 224)
        im = im.resize((w * scale // min(w, h), h * scale // min(w, h)), Image.Resampling.BICUBIC)
        x, y = round((im.width - n) / 2), round((im.height - n) / 2)
        return np.array(im.crop((x, y, x + n, y + n)), dtype=np.uint8)


def load_v3():
    import timm
    from safetensors.torch import load_file

    net = timm.create_model(
        "vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, global_pool="token"
    )
    net.load_state_dict(
        load_file(str(ROOT / "artifacts/dinov3-b16/model.safetensors")), strict=True
    )
    assert net.num_prefix_tokens == 5
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def build(dataset, enc, rows, bs=48):
    dest = RUN / "02_features" / dataset / enc
    dest.mkdir(exist_ok=True, parents=True)
    v3 = enc == "dinov3-b16"
    if (dest / "READY.json").is_file():
        print("Reusing feature bank", dest, flush=True)
        bank = FeatureCache(dest)
        assert bank.metadata["run"] == RUN.name and bank.metadata["index_sha256"] == digest(
            OUT / (dataset + ".csv")
        )
        return
    D = ROOT / "artifacts"
    n = 256 if v3 else 224
    dev = torch.device("cuda")
    source = get_json(ROOT / "config" / ("dinov3.json" if v3 else "dinov2.json"))
    if digest(ROOT / source["path"]) != source["sha256"]:
        raise ValueError(f"Wrong SHA-256 for {source['path']}. Check config/{enc[:6]}.json.")
    if v3:
        model = load_v3().to(dev)
    else:
        model, md = _load_backbone(
            argparse.Namespace(dinov2_repo=D / "dinov2", weights=D / "dinov2_vitb14_pretrain.pth"),
            dev,
        )
        assert md["weights_sha256"] == source["sha256"]
    mean = torch.tensor(IMAGENET_MEAN, device=dev).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).reshape(1, 3, 1, 1)
    size = len(rows)
    array = np.lib.format.open_memmap(
        dest / "tokens.npy", "w+", dtype=np.float16, shape=(size, 257, 768)
    )
    start = time.monotonic()
    print(dataset, enc, "begin", size, flush=True)
    with ThreadPoolExecutor(6) as pool:
        queue = deque()
        for i in range(size + bs * 3):
            if i < size:
                queue.append(pool.submit(rgb, (ROOT / rows[i]["file"]).read_bytes(), n))
            j = i - bs * 3 + 1
            if j < 1 or (j % bs and j != size):
                continue
            count = (j - 1) % bs + 1
            batch = (
                torch.from_numpy(np.stack([queue.popleft().result() for _ in range(count)]))
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            x = batch.to(dev, dtype=torch.float32).div_(255).sub_(mean).div_(std)
            z = model.forward_features(x)
            t = (
                torch.cat([z[:, :1], z[:, 5:]], 1)
                if v3
                else torch.cat([z["x_norm_clstoken"][:, None, :], z["x_norm_patchtokens"]], 1)
            )
            assert t.shape == (count, 257, 768)
            a = t.half().cpu().numpy()
            assert (a.view(np.uint16) & 0x7C00).max() < 0x7C00
            array[j - count : j] = a
            if j % (bs * 20) == 0 or j == size:
                print(dataset, enc, j, size, round(time.monotonic() - start, 1), flush=True)
        assert not queue
    array.flush()
    del array, model, z, t
    torch.cuda.empty_cache()
    names = {int(r["label_zero_based"]): r["class_name"] for r in rows}
    fixed = dataset in ("flowers", "aircraft")
    np.save(
        dest / "labels.npy", np.array([int(r["label_zero_based"]) for r in rows], dtype=np.int64)
    )
    np.save(dest / "image_ids.npy", np.array([int(r["image_id"]) for r in rows], dtype=np.int64))
    np.save(dest / "is_train.npy", np.array([r["source_split"] != "test" for r in rows]))
    if fixed:
        np.save(
            dest / "validation.npy", np.array([r["source_split"] == "validation" for r in rows])
        )
    save(
        dest / "metadata.json",
        dict(
            format_version=1,
            run=RUN.name,
            dataset=dataset,
            backbone=enc,
            weights_sha256=source["sha256"],
            class_names=[names[i] for i in range(len(names))],
            official_validation=fixed,
            index_sha256=digest(OUT / (dataset + ".csv")),
            preprocess=dict(
                resize_short_edge=round(n * 256 / 224),
                resize_filter="bicubic",
                center_crop=n,
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ),
    )
    c = FeatureCache(dest)
    for seed in SEEDS:
        p = make_protocol(c.labels, c.is_train, *SPECS[dataset][-2:], 0.2, seed, c.validation)
        ref = get_json(OUT / "splits" / dataset / f"seed-{seed}.json")
        assert ref["stages"] == [s.tolist() for s in p.stages]
        for k in ("train", "validation", "test"):
            assert ref["image_ids"][k] == c.image_ids[getattr(p, k + "_indices")].tolist()
    save(
        dest / "READY.json",
        dict(
            shape=[size, 257, 768],
            sha256=digest(dest / "tokens.npy"),
            seconds=time.monotonic() - start,
        ),
    )
    print("Verified", dataset, enc, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("dataset", choices=list(SPECS))
    arg.add_argument("encoder", choices=["dinov2-b14", "dinov3-b16"])
    arg.add_argument("--batch-size", type=int, default=48)
    opt = arg.parse_args()
    if opt.batch_size < 1:
        arg.error("--batch-size must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check your PyTorch build and NVIDIA driver.")
    torch.set_num_threads(3)
    name = opt.dataset
    audit(name)
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as fp:
        build(name, opt.encoder, list(csv.DictReader(fp)), opt.batch_size)
