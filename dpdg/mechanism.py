from .score import *


def grid_geometry(table, n=224):
    w = np.array([int(t["width"]) for t in table])
    h = np.array([int(t["height"]) for t in table])
    edge = round(n * 256 / 224)
    rw = w * edge // np.minimum(w, h)
    rh = h * edge // np.minimum(w, h)
    return np.stack([rw / w, rh / h], 1), np.rint((np.stack([rw, rh], 1) - n) / 2)


def annotations(table, ids, n):
    C = ROOT / "data/CUB_200_2011"
    box = np.loadtxt(C / "bounding_boxes.txt")[:, 1:][ids - 1]
    points = np.loadtxt(C / "parts/part_locs.txt").reshape(-1, 15, 5)[ids - 1]
    scale, off = grid_geometry([table[i - 1] for i in ids], n)
    top = (box[:, :2] - 1) * scale - off
    end = (box[:, :2] - 1 + box[:, 2:]) * scale - off
    xy = (points[:, :, 2:4] - 1) * scale[:, None, :] - off[:, None, :]
    visible = (points[:, :, 4] > 0) & (xy >= 0).all(-1) & (xy < n).all(-1)
    cell = (xy // (n // 16)).astype(int)
    patchid = np.where(visible, cell[:, :, 0] + cell[:, :, 1] * 16, -1)
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16)), -1).reshape(-1, 2) * (n // 16)
    area = (
        np.minimum(grid[None] + n // 16, end[:, None]) - np.maximum(grid[None], top[:, None])
    ).clip(0).prod(-1) / (n // 16) ** 2
    return area, patchid, xy


from .cache import rgb
from PIL import Image

A = V / "mechanism"
A.mkdir(exist_ok=True)


def loadmain(j, b):
    assert complete(j)
    m = model(j)
    m.load_state_dict(torch.load(j.d / "source.pt", weights_only=True, map_location="cpu"))
    sethead(m, j.d / "warm.pt")
    return m.requires_grad_(False).eval()


def describe(m, t):
    ec = m.descriptors(t)
    if isinstance(m, DPDG):
        proj = m.dg_projection
        h = F.softplus(
            torch.bmm(ec[:, 128:].reshape(-1, 4, 128).transpose(0, 1), proj.w).transpose(0, 1)
            + proj.b
        ).flatten(1)
        z, u, v, _ = proj(ec)
        return dict(input=ec, pre=h, local=u, whole=v, fused=z)
    h = m.responses(t)
    return dict(input=ec, pre=h, local=m.compete(h), fused=m.compete(h))


def gaps(z, y, ps):
    z = norm(z)
    cnt = torch.bincount(y, minlength=200)
    sums = torch.zeros(200, z.shape[1], device=D)
    sums.index_add_(0, y, z)
    within = (sums.square().sum(1) - cnt) / (cnt * (cnt - 1))
    means = sums / cnt[:, None]
    a, b = torch.tensor(ps, device=D).T
    near = (within[a] + within[b]) * 0.5
    far = (means[a] * means[b]).sum(1)
    return dict(
        within=float(near.mean()), between=float(far.mean()), gap=float((near - far).mean())
    )


def geometry(j, m, b, p, test, arr):
    result = []
    comp = []
    use = []
    parts = collections.defaultdict(list)
    for chunk in test.split(128):
        for k, z in describe(m, chunk.float()).items():
            parts[k].append(z)
    x = {k: torch.cat(z) for k, z in parts.items()}
    y = torch.as_tensor(b.labels[p.test_indices], device=D)
    ps = pairs("cub", "dinov2-b14", j.s)
    which = {
        "25": ps,
        "85": sorted({tuple(q) for s in SEEDS for q in pairs("cub", "dinov2-b14", s)}),
    }
    pred = {
        k: m.classify(z).cpu().numpy() for k, z in x.items() if k in ["local", "whole", "fused"]
    }
    assert np.array_equal(pred["fused"].argmax(1), arr["main"].argmax(1))
    for title, li in which.items():
        for k, z in x.items():
            result.append(dict(arm=j.arm, seed=j.s, pairs=title, layer=k, **gaps(z, y, li)))
        if j.arm != "M3":
            result.append(
                dict(
                    arm=j.arm,
                    seed=j.s,
                    pairs=title,
                    layer="overlap",
                    **gaps((x["local"] > 0).float(), y, li),
                )
            )
    if j.arm != "M3":
        counts = x["local"].gt(0).float().sum(0).cpu().numpy()
        assert counts.sum() == 205 * len(y)
        for n, q in enumerate(np.split(counts, 4 if j.arm == "M6" else 1)):
            use.append(
                dict(
                    arm=j.arm,
                    seed=j.s,
                    group=n + 1,
                    unused=float((q == 0).mean()),
                    coverage=float((q > 0).mean()),
                    active_per_image=float(q.sum() / len(y)),
                )
            )
    if "whole" in pred:
        truth = arr["truth"]
        hard = np.isin(y.cpu().numpy(), np.unique(ps))
        a, g, z = [pred[k].argmax(1) == truth for k in ("local", "whole", "fused")]
        for name, ix in dict(
            all=np.ones(len(a), bool), old=truth < 190, new=truth >= 190, hard=hard, other=~hard
        ).items():
            comp.append(
                dict(
                    arm=j.arm,
                    seed=j.s,
                    subset=name,
                    n=int(ix.sum()),
                    **{
                        k: int(x[ix].sum())
                        for k, x in dict(
                            local=a,
                            whole=g,
                            fused=z,
                            both=a & g,
                            only_local=a & ~g,
                            only_whole=g & ~a,
                            neither=~a & ~g,
                            rescued=z & ~a & ~g,
                            broken=~z & (a | g),
                            lost_both=~z & a & g,
                        ).items()
                    },
                )
            )
    return result, comp, use


def direct(m, x):
    raw, patch, att = m.pool_descriptors(x)
    proj = m.dg_projection
    e = m.input_norm(raw)
    local = (
        torch.bmm(e[:, 128:].reshape(-1, 4, 128).transpose(0, 1), proj.w).transpose(0, 1) + proj.b
    )
    peak = local.flatten(1).argmax(1)
    gr = peak // 512
    col = peak % 512
    ar = torch.arange(len(x), device=D)
    w = e.new_zeros(len(x), 5, 128)
    w[ar, 1 + gr] = proj.w[gr, :, col]
    w = w.flatten(1)
    scale = (raw.var(1, unbiased=False) + m.input_norm.eps).sqrt()
    offset = proj.b[gr, col] + (w * m.input_norm.bias).sum(1)
    c = w * m.input_norm.weight
    c = (c - c.mean(1, keepdim=True)).view(len(x), 5, 128)[:, 1:] / scale[:, None, None]
    offset = offset + (c.sum(1) * m.descriptor_projection.bias).sum(1)
    route = ((c @ (patch - m.descriptor_projection.bias).transpose(1, 2)) * att).sum(1)
    residual = (offset + route.sum(1) - local.flatten(1).max(1).values).abs()
    assert residual.max() < 0.00025
    return route, peak, residual


def predict(m, x):
    if isinstance(m, DPDG):
        l, a, g, _, _ = m.both(x)
        return torch.stack([l, m.classify(a), m.classify(g)], 1)
    return m(x)[:, None, :]


def heatmaps(m, x, mu, truth, rivals, random_masks):
    ar = torch.arange(len(x), device=D)
    base = predict(m, x)

    def select(q):
        return q[ar, :, truth] - q[ar, :, rivals]

    target = select(base)
    order = base[:, 0].topk(2, 1).indices
    values = []
    for t in range(0, 256, 16):
        k = torch.arange(t, t + 16, device=D)
        # Replace exactly one spatial patch by its training-only location mean.
        tmp = x[:, None].expand(-1, 16, -1, -1).clone()
        tmp[:, torch.arange(16, device=D), 1 + k] = mu[1 + k]
        q = predict(m, tmp.flatten(0, 1)).reshape(len(x), 16, base.shape[1], -1)
        delta = q[ar, :, :, truth] - q[ar, :, :, rivals]
        values.append(target[:, None] - delta)
    maps = torch.cat(values, 1).transpose(1, 2)
    ranks = maps[:, 0].argsort(1, descending=True)
    occ = torch.cat([ranks[:, None, :10], ranks[:, None, -10:], random_masks], 1)
    tmp = x[:, None].expand(-1, occ.shape[1], -1, -1).clone()
    tmp[ar[:, None, None], torch.arange(occ.shape[1], device=D)[None, :, None], 1 + occ] = mu[
        1 + occ
    ]
    v = m(tmp.flatten(0, 1)).view(len(x), occ.shape[1], -1)
    d = base[:, 0, None] - v
    stats = torch.stack(
        [
            d[ar, :, truth],
            d[ar, :, order[:, 0]] - d[ar, :, order[:, 1]],
            (base[:, 0].argmax(1) == truth).float()[:, None]
            - (v.argmax(2) == truth[:, None]).float(),
            d[ar, :, truth] - d[ar, :, rivals],
        ],
        2,
    )
    return maps, torch.cat([stats[:, :2], stats[:, 2:].mean(1, keepdim=True)], 1)


def localstats(maps, ids, table, arm, s):
    area, part, _ = annotations(table, ids, 224)
    loc = []
    for k, h in maps.items():
        h = np.maximum(0, h)
        top = np.argsort(-h, axis=1, kind="stable")[:, :10]
        weight = h / np.maximum(h.sum(1, keepdims=True), 1e-12)
        for key, ii in dict(
            all=list(range(15)), head=[1, 4, 5, 6, 10, 14], wings=[8, 12], beak=[1], tail=[13]
        ).items():
            visible = (part[:, ii] >= 0).any(1)
            hit = part[:, ii, None] == top[:, None, :]
            loc.append(
                dict(
                    arm=arm,
                    seed=s,
                    branch=k,
                    part=key,
                    visible=int(visible.sum()),
                    hit1=float(hit[visible, :, 0].any(1).mean()),
                    hit10=float(hit[visible].any((1, 2)).mean()),
                    box_mass=float((weight * area).sum(1).mean()),
                    box_area=float(area.mean()),
                    top10_mass=float(np.take_along_axis(weight, top, axis=1).sum(1).mean()),
                )
            )
    return loc


@torch.inference_mode()
def process():
    T.mkdir(exist_ok=True)
    plan = read(ROOT / "config/visual_sample.json")
    ids = np.array(plan["ids"])
    table = readcsv(OUT / "cub.csv")
    jj = [j for j in jobs() if j.tag == 0 and j.arm in ("M1", "M3", "M6")]
    b = FeatureCache(path_cache("cub", "dinov2-b14"))
    tt = np.flatnonzero(~b.is_train)
    test = torch.empty(len(tt), 257, 768, device=D, dtype=torch.float16)
    for st in range(0, len(tt), 256):
        test[st : st + 256].copy_(b.read(tt[st : st + 256]))
    pick = np.searchsorted(b.image_ids[tt], ids)
    assert np.array_equal(b.image_ids[tt][pick], ids)
    assert np.array_equal(b.labels[tt][pick], np.arange(200))
    batch = test[torch.as_tensor(pick, device=D)].float()
    rng = np.random.default_rng(plan["seed"])
    random_masks = torch.as_tensor(
        rng.random((len(ids), plan["random_masks"], 256)).argsort(2)[:, :, :10], device=D
    )
    geometry_rows = []
    complement = []
    usage = []
    masks = []
    location = []
    for s in SEEDS:
        current = [j for j in jj if j.s == s]
        p = protocol(b, current[0].c)
        assert np.array_equal(tt, p.test_indices)
        data = {j.arm: npz(j.d / "warm_test.npz") for j in current}
        y = data["M6"]["truth"][pick]
        combo = np.mean([z["main"][pick] for z in data.values()], 0)
        combo[np.arange(len(y)), y] = -np.inf
        rival = combo.argmax(1)
        truth = torch.as_tensor(y, device=D)
        rivals = torch.as_tensor(rival, device=D)
        mu = torch.zeros(257, 768, device=D)
        for start in range(0, len(p.train_indices), 128):
            mu += b.read(p.train_indices[start : start + 128]).to(D).float().sum(0)
        mu /= len(p.train_indices)
        for j in current:
            f = A / f"{j.arm}_{s}.npz"
            print(time.ctime(), "analyze", j.arm, s, flush=True)
            m = loadmain(j, b)
            g, c, u = geometry(j, m, b, p, test, data[j.arm])
            geometry_rows.extend(g)
            complement.extend(c)
            usage.extend(u)
            if not f.exists():
                pieces = []
                occ = []
                for idx in torch.arange(len(ids), device=D).split(8):
                    result, stats = heatmaps(
                        m, batch[idx], mu, truth[idx], rivals[idx], random_masks[idx]
                    )
                    pieces.append(result.cpu())
                    occ.append(stats.cpu())
                values = torch.cat(pieces).numpy()
                record = dict(
                    fused=values[:, 0],
                    occlusion=torch.cat(occ).numpy(),
                    prediction=data[j.arm]["main"][pick].argmax(1),
                    order=p.class_order,
                    truth=y,
                    rival=rival,
                    image_ids=ids,
                )
                if j.arm != "M1":
                    record.update(local=values[:, 1], whole=values[:, 2])
                if j.arm == "M6":
                    routes, peak, err = direct(m, batch)
                    record.update(
                        single=routes.cpu().numpy(),
                        unit=peak.cpu().numpy(),
                        residual=err.cpu().numpy(),
                    )
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, **record)
                os.replace(tmp, f)
            record = npz(f)
            assert all(np.isfinite(x).all() for x in record.values()) and np.array_equal(
                record["image_ids"], ids
            )
            loc = localstats(
                {k: v for k, v in record.items() if k in ("fused", "local", "whole", "single")},
                ids,
                table,
                j.arm,
                s,
            )
            location.extend(loc)
            for k, v in zip(["highest", "lowest", "random"], record["occlusion"].mean(0)):
                masks.append(
                    dict(
                        arm=j.arm,
                        seed=s,
                        mask=k,
                        true_logit_drop=float(v[0]),
                        original_margin_drop=float(v[1]),
                        accuracy_drop_pp=100 * float(v[2]),
                        common_margin_drop=float(v[3]),
                    )
                )
            del m
    for name, rows in [
        ("geometry", geometry_rows),
        ("branch", complement),
        ("use", usage),
        ("occlusion", masks),
        ("location", location),
    ]:
        write(T / (name + ".csv"), rows)
    print("MECHANISM CHECKED", flush=True)


if __name__ == "__main__":
    process()
