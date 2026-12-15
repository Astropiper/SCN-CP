from .common import *


class Stepper:
    """Capture only full batches. Short batches follow the eager path with no padding."""

    def __init__(self, m, legacy=False):
        self.legacy = legacy
        self.m = m
        self.opt = torch.optim.AdamW(
            m.parameters(), lr=0.0003, weight_decay=0.01, capturable=not legacy
        )
        self.graphs = {}
        self.mask = torch.zeros((1, len(m.class_weights)), device=D, dtype=torch.bool)
        self.stage(len(m.class_weights))
        self.warmups = 0

    def stage(self, n):
        self.n = n
        self.mask.zero_()
        self.mask[:, n:] = True

    def forward(self, t, y, b):
        self.opt.zero_grad(set_to_none=True)
        scores = self.m(t.float())
        l = scores[:, : self.n] if self.legacy else scores.masked_fill(self.mask, -torch.inf)
        loss = F.cross_entropy(l[:b], y[:b])
        if len(y) > b:
            loss = 0.5 * (loss + F.cross_entropy(l[b:], y[b:]))
        loss.backward()
        self.opt.step()
        return loss.detach()

    def run(self, t, y, b):
        key = len(y)
        if self.legacy or b != 32 or self.warmups < 3:
            self.warmups += 1
            return self.forward(t, y, b)
        if key not in self.graphs:
            a = t.clone()
            v = y.clone()
            gr = torch.cuda.CUDAGraph()
            stream = torch.cuda.current_stream()
            gr.capture_begin()
            loss = self.forward(a, v, b)
            gr.capture_end()
            self.graphs[key] = (a, v, gr, loss)
        a, v, gr, loss = self.graphs[key]
        a.copy_(t)
        v.copy_(y)
        gr.replay()
        return loss.clone()

    def count(self):
        assert len(self.opt.state) == len(list(self.m.parameters()))
        n = {int(v["step"]) for v in self.opt.state.values()}
        assert len(n) == 1
        return n.pop()


def predict_stats(logits, y, old):
    pred = logits.argmax(1)
    hit = y == pred
    return dict(
        accuracy=float(hit.mean()),
        old_accuracy=float(hit[y < old].mean()) if old else None,
        new_accuracy=float(hit[y >= old].mean()),
        class_accuracy=(
            np.bincount(y[hit], minlength=logits.shape[1])
            / np.bincount(y, minlength=logits.shape[1])
        ).tolist(),
    )


def batch_schedule(ix, buf, rng):
    ids = []
    for epoch in range(10):
        perm = rng.permutation(ix)
        for start in range(0, len(perm), 32):
            cur = perm[start : start + 32]
            ids.append(np.r_[cur, -1 - buf.sample_indices(len(cur))] if len(buf) else cur)
    return ids


def replay_map(cache, ix, buffer, prior, seed):
    """Reproduce buffer row identity with metadata only. Keep old tokens in the replay buffer."""
    old = cache.labels[prior]
    new = cache.labels[ix]
    seen = sorted(set(old.tolist()) | set(new.tolist()))
    q, rem = divmod(buffer.capacity, len(seen))
    selections = []
    for rank, label in enumerate(seen):
        k = q + int(rank < rem)
        if label in new:
            eligible = ix[new == label]
            sel = np.random.default_rng([seed, label]).choice(
                eligible, size=min(len(eligible), k), replace=False
            )
        else:
            sel = prior[old == label][:k]
        selections.append(sel)
    out = np.concatenate(selections)
    assert np.array_equal(cache.labels[out], buffer.labels) and len(set(out)) == len(buffer)
    return out


def fithead(m, buf, p, order):
    m.requires_grad_(False).eval()
    w = m.class_weights
    with torch.no_grad():
        z = torch.cat([m.encode(t.to(D).float()) for t in buf._tokens.split(32)])
    yy = torch.as_tensor(p.class_to_column[buf.labels], device=D)
    w.requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=0.0003, weight_decay=0.0)
    hist = []
    for epoch in order:
        losses = []
        for ids in torch.as_tensor(epoch, device=D).split(32):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.classify(z[ids]), yy[ids])
            loss.backward()
            opt.step()
            losses.append(loss.detach() * len(ids))
        hist.append(float(torch.stack(losses).sum() / len(buf)))
    assert int(opt.state[w]["step"]) == 5 * math.ceil(len(buf) / 32) and np.isfinite(hist).all()
    return hist


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def weights(m):
    return {k: t.detach().cpu().clone() for k, t in m.state_dict().items()}


def init(j, b):
    j.d.mkdir(exist_ok=True, parents=True)
    p = protocol(b, j.c)
    split_check(b, p, dict(dataset=j.ds, seed=str(j.s)))
    m = model(j)
    hist = []
    conf = dict(
        id=j.i,
        row=j.row,
        model_config=j.c,
        class_order=p.class_order.tolist(),
        stages=[x.tolist() for x in p.stages],
        optimizer="AdamW",
        lr=0.0003,
        wd=0.01,
        batch=32,
        epochs=10,
        head_epochs=5 if j.replay else 0,
        head_wd=0,
        head_lr=0.0003,
        backbone=b.metadata,
        features=read(path_cache(j.ds, j.enc) / "READY.json")["sha256"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        code=hashes(),
        start=time.ctime(),
        inputs={k: signature(v.numpy()) for k, v in weights(m).items()},
    )
    atomic(j.d / "config.json", conf)
    return NS(
        j=j,
        m=m,
        p=p,
        hist=hist,
        opt=Stepper(m, legacy=j.arm in ("M0", "M1") and j.tag != 6),
        stream=torch.cuda.Stream(),
        t=time.monotonic(),
    )


def hashes():
    return {
        f.relative_to(ROOT).as_posix(): digest(f)
        for name in ("dpdg", "scn_cp")
        for f in sorted((ROOT / name).glob("*.py"))
    }


def state(u, b):
    j = u.j
    return NS(
        j=j,
        p=u.p,
        buf=ReplayBuffer((257, 768), 394760 * 5 * j.n if j.replay else 0, j.s),
        rng=np.random.default_rng([j.s, 1]),
        prior=np.array([], dtype=np.int64),
        reg=hashlib.sha256(),
        old=0,
        total=0,
        draws=0,
        replays=0,
        ytest=u.p.class_to_column[b.labels[u.p.test_indices]],
        orders=[],
    )


def stage(s, b, t, train_it):
    p = s.p
    buf = s.buf
    cl = p.stages[t]
    ix = p.train_indices[np.isin(b.labels[p.train_indices], cl)]
    s.ix = ix
    s.seen = s.old + len(cl)
    yy = p.class_to_column[b.labels[ix]]
    assert len(ix) and yy.min() == s.old and yy.max() == s.seen - 1 and np.all(b.is_train[ix])
    assert len(buf) == len(s.prior) and (
        not len(buf) or p.class_to_column[buf.labels].max() < s.old
    )
    seq = batch_schedule(ix, buf, s.rng)
    sel = np.concatenate(seq)
    sizes = list(map(len, seq))
    s.lengths = sizes
    s.total += len(seq)
    s.draws += int((sel >= 0).sum())
    s.replays += int((sel < 0).sum())
    assert (sel >= 0).sum() == 10 * len(ix) and (sel < 0).sum() == (10 * len(ix) if len(buf) else 0)
    assert len(seq) == 10 * math.ceil(len(ix) / 32)
    s.reg.update(sel.tobytes())
    s.orders.append(
        dict(
            stage=t + 1,
            seen=s.seen,
            first_new_column=s.old,
            steps=len(seq),
            batch_hash=s.reg.hexdigest(),
            training_rows=signature(ix),
            before_rows=signature(s.prior),
            memory_before=len(buf),
        )
    )
    s.loc = np.full(len(b.labels), -1, dtype=np.int64)
    s.loc[ix] = np.arange(len(ix))
    if train_it:
        # Only current class training rows plus quota-limited replay enter the optimizer.
        s.x = b.read(ix)
        s.xt = torch.empty((len(ix) + len(buf), 257, 768), device=D, dtype=torch.float16)
        s.xt[: len(ix)].copy_(s.x)
        if len(buf):
            s.xt[len(ix) :].copy_(buf._tokens)
        s.yt = torch.tensor(np.r_[yy, p.class_to_column[buf.labels]], device=D)
        ids = np.empty_like(sel)
        m = sel < 0
        ids[~m] = s.loc[sel[~m]]
        ids[m] = len(ix) - 1 - sel[m]
        assert ids.min() >= 0 and ids.max() < len(s.xt)
        s.batches = torch.as_tensor(ids, device=D).split(sizes)
    else:
        s.x = None


def advance(s, b):
    if s.j.replay:

        def only_current(rows):
            assert (s.loc[rows] >= 0).all()
            return s.x[torch.as_tensor(s.loc[rows])] if s.x is not None else b.read(rows)

        s.buf.update(b, s.ix, read_new=only_current)
        s.prior = replay_map(b, s.ix, s.buf, s.prior, s.j.s)
        assert s.buf.used_bytes <= s.buf.budget_bytes and np.isin(s.prior, s.p.train_indices).all()
    s.orders[-1].update(replay_bytes=s.buf.used_bytes, after_rows=signature(s.prior))
    s.old = s.seen
    s.xt = s.yt = s.x = s.batches = None


@torch.no_grad()
def logits(m, x, seen, idx=None, bs=128):
    m.eval()
    if idx is None:
        q = x.split(bs)
    else:
        q = (x.index_select(0, i) for i in torch.as_tensor(idx, device=D).split(bs))
    out = torch.cat([m(t.float())[:, :seen] for t in q]).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def loop(units, b, test):
    states = {}
    train_it = units[0].j.train
    for u in units:
        if u.j.s not in states:
            states[u.j.s] = state(u, b)
        u.s = states[u.j.s]
        assert np.array_equal(u.s.p.class_order, u.p.class_order)
    for step in range(len(units[0].p.stages)):
        for s in states.values():
            stage(s, b, step, train_it)
        if train_it:
            for u in units:
                u.opt.stage(u.s.seen)
                u.losses = []
                u.m.train()
            torch.cuda.synchronize()
            for ix in range(max(len(s.batches) for s in states.values())):
                for u in units:
                    s = u.s
                    if ix >= len(s.batches):
                        continue
                    ii = s.batches[ix]
                    cur = len(ii) // (2 if len(s.buf) else 1)
                    with torch.cuda.stream(u.stream):
                        cost = u.opt.run(s.xt.index_select(0, ii), s.yt.index_select(0, ii), cur)
                        u.losses.append(cost * cur)
                if ix % 128 == 127:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            for u in units:
                s = u.s
                assert u.opt.count() == s.total
                costs = (torch.stack(u.losses).view(10, -1).sum(1) / len(s.ix)).tolist()
                assert np.isfinite(costs).all()
                ii = np.flatnonzero(s.ytest < s.seen)
                z = logits(u.m, test, s.seen, ii)
                stats = predict_stats(z, s.ytest[ii], s.old)
                u.hist.append(
                    dict(
                        stage=step + 1,
                        optimizer_steps=len(s.lengths),
                        seen_classes=s.seen,
                        first_new_column=s.old,
                        epoch_losses=costs,
                        **stats,
                    )
                )
                atomic(
                    u.j.d / "progress.json",
                    dict(stage=step + 1, steps=s.total, loss=costs[-1], time=time.ctime()),
                )
            if step == 0 or step + 1 == len(units[0].p.stages):
                log(
                    "stage",
                    step + 1,
                    "steps",
                    units[0].s.total,
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 1048576,
                )
        for s in states.values():
            advance(s, b)
        for u in units:
            h = u.hist[step]
            o = u.s.orders[step]
            assert (
                h["first_new_column"] == o["first_new_column"]
                and h.get("steps", h.get("optimizer_steps")) == o["steps"]
            )
            assert h.get("batch_hash", o["batch_hash"]) == o["batch_hash"]
            assert (
                h.get("replay_bytes_after_stage", h.get("replay_bytes", o["replay_bytes"]))
                == o["replay_bytes"]
            )
            if "new_train_draws" in h:
                assert h["new_train_draws"] == 10 * len(u.s.ix) and h["replay_train_draws"] == (
                    10 * len(u.s.ix) if o["memory_before"] else 0
                )
    for u in units:
        u.opt = None
    for s in states.values():
        j = s.j
        assert (
            s.total == sum(a["steps"] for a in s.orders) and s.draws == len(s.p.train_indices) * 10
        )
        if j.ds == "cub":
            assert s.total == (1500 if j.mode == "joint" else 1550)
        if j.replay:
            assert len(s.buf) == 5 * j.n and (np.bincount(s.buf.labels, minlength=j.n) == 5).all()
            rng = np.random.default_rng([j.s, 604])
            s.order = np.stack([rng.permutation(len(s.buf)) for _ in range(5)])
            h = hashlib.sha256()
            for a in [s.buf._tokens.numpy(), s.buf.labels, s.order]:
                h.update(memoryview(a))
            s.head_hash = h.hexdigest()
        else:
            assert not s.replays and not len(s.buf)
            s.head_hash = ""
    torch.cuda.synchronize()


@torch.no_grad()
def evaluate(u, b, test, val, tag):
    j = u.j
    p = u.p
    out = {}
    for key, x, rows in [("test", test, p.test_indices), ("val", val, p.validation_indices)]:
        z = logits(u.m, x, j.n, bs=96 if j.arm in ("M0", "M1") else 128)
        yy = p.class_to_column[b.labels[rows]]
        np.savez(
            u.j.d / f"{tag}_{key}.npz",
            main=z,
            truth=yy,
            image_ids=b.image_ids[rows],
            class_order=p.class_order,
        )
        out[key] = float((z.argmax(1) == yy).mean())
        if key == "test" and tag == "source":
            assert out[key] == u.hist[-1]["accuracy"], (j.i, out, u.hist[-1]["accuracy"])
    return out


def finish(u, b, test):
    s = u.s
    j = u.j
    d = j.d
    orig = weights(u.m)
    torch.save(orig, d / "source.pt")
    atomic(d / "stages.json", u.hist)
    atomic(
        d / "audit.json",
        dict(
            batches=s.orders,
            train_draws=s.draws,
            replay_draws=s.replays,
            train_steps=s.total,
            final_replay_image_ids=b.image_ids[s.prior].tolist(),
            memory_order=s.head_hash,
            regular=s.reg.hexdigest(),
            head_steps=int(j.row["分类头续训步数"]),
        ),
    )
    val = b.read(u.p.validation_indices).to(D)
    source = evaluate(u, b, test, val, "source")
    final = source
    if j.replay:
        if j.train or j.refit:
            losses = fithead(u.m, s.buf, u.p, s.order)
            torch.save(
                dict(
                    class_weights=u.m.class_weights.detach().cpu(),
                    losses=losses,
                    memory=s.head_hash,
                ),
                d / "warm.pt",
            )
            head = d / "warm.pt"
        assert all(
            torch.equal(v.cpu(), orig[k])
            for k, v in u.m.state_dict().items()
            if k != "class_weights"
        )
        final = evaluate(u, b, test, val, "warm")
    if j.train:
        other = model(j)
        other.load_state_dict(torch.load(d / "source.pt", weights_only=True, map_location="cpu"))

    assert all(torch.equal(v.cpu(), orig[k]) for k, v in other.state_dict().items())
    if j.replay:
        sethead(other, head)
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in u.m.state_dict().items())
    # Restore trainability as well as state_dict. Frozen LayerNorm may use a different kernel.
    for key, t in other.named_parameters():
        t.requires_grad_(u.m.get_parameter(key).requires_grad)
    assert np.array_equal(logits(other, test[:48], j.n), logits(u.m, test[:48], j.n))
    tag = "warm" if j.replay else "source"
    with np.load(d / f"{tag}_test.npz") as pred:
        reloaded = logits(other, test, j.n, bs=96 if j.arm in ("M0", "M1") else 128)
        assert np.array_equal(reloaded, pred["main"])
    atomic(
        d / "reload.json",
        dict(
            test_rows=len(reloaded),
            exact=True,
            requires_grad=[key for key, t in other.named_parameters() if t.requires_grad],
        ),
    )
    hf = {
        f.name: digest(f)
        for f in d.iterdir()
        if f.suffix in (".pt", ".npz", ".json") and f.name not in ("progress.json", "DONE.json")
    }
    atomic(
        d / "DONE.json",
        dict(
            id=j.i,
            sha256=hf,
            source=source,
            final=final,
            steps=s.total + int(j.row["分类头续训步数"]),
            seconds=time.monotonic() - u.t,
        ),
    )
    log("ok", j.i, j.ds, j.enc, j.arm, j.w, j.k, j.mode, j.s, "Top1", round(100 * final["test"], 3))


def runbatch(group, b, test):
    log(
        "start",
        [(j.i, j.arm, j.s) for j in group],
        "free MiB",
        torch.cuda.mem_get_info()[0] // 1048576,
    )
    torch.cuda.reset_peak_memory_stats()
    units = [init(j, b) for j in group]
    for u in units:
        assert np.array_equal(u.p.test_indices, units[0].p.test_indices)
    loop(units, b, test)
    for u in units:
        finish(u, b, test)
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(
        description="DP-DG fresh runs, resume finished jobs by checksum."
    )
    parser.add_argument(
        "--study",
        choices=["cub", "transfer", "full"],
        help="M1/M6 study. Only --arms, --seeds and --parallel are used with this option.",
    )
    parser.add_argument("--dataset", choices=[*SPECS, "all"], default="cub")
    parser.add_argument(
        "--encoder", choices=["dinov2-b14", "dinov3-b16", "all"], default="dinov2-b14"
    )
    parser.add_argument("--arms", nargs="+", choices=["M0", "M1", "M3", "M6"], default=["M1", "M6"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument(
        "--protocol", choices=["joint", "incremental-no-replay", "replay", "all"], default="replay"
    )
    parser.add_argument("--parallel", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--width", type=int, choices=[512, 1024, 2048, 4096], default=2048)
    parser.add_argument(
        "--all", action="store_true", help="All 320 rows; ignores filters except parallelism"
    )
    a = parser.parse_args()
    selected = [
        j
        for j in jobs()
        if a.all
        or (
            j.ds in SPECS
            and a.dataset in (j.ds, "all")
            and a.encoder in (j.enc, "all")
            and j.arm in a.arms
            and j.s in a.seeds
            and a.protocol in (j.mode, "all")
            and j.w == a.width
        )
    ]
    if a.study:
        from .reproduce import select

        if a.all or not set(a.arms).issubset({"M1", "M6"}):
            parser.error("--study only supports M1/M6 and cannot be combined with --all")
        selected = select(a.study, a.arms, a.seeds)
    if not selected:
        parser.error("No matching planned condition. Inspect config/matrix.csv")
    print("Selected", len(selected))
    for ds, enc in sorted({(j.ds, j.enc) for j in selected}):
        group = [j for j in selected if (j.ds, j.enc) == (ds, enc) and not complete(j)]
        if not group:
            continue
        b = bank_check(ds, enc)
        ids = np.flatnonzero(~b.is_train)
        test = torch.empty((len(ids), 257, 768), device=D, dtype=torch.float16)
        for i in range(0, len(ids), 256):
            test[i : i + 256].copy_(b.read(ids[i : i + 256]))
        for mode in ("joint", "incremental-no-replay", "replay"):
            sub = sorted([j for j in group if j.mode == mode], key=lambda j: (j.s, j.w, j.arm))
            for i in range(0, len(sub), a.parallel):
                batch = sub[i : i + a.parallel]
                assert all(np.array_equal(protocol(b, j.c).test_indices, ids) for j in batch)
                runbatch(batch, b, test)
                gc.collect()
                torch.cuda.empty_cache()
        del test, b
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        main()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check your PyTorch build and NVIDIA driver.")
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
