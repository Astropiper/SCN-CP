"""Fixed-budget DG study. Train on current rows and replay only. Evaluate separately."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from refit_heads import BirdClassifier, FeatureCache, digest, encode, fit, make_protocol, schedule, write
from scn_cp.boundary import boundary_code
from scn_cp.replay import ReplayBuffer
from scn_cp.train import _fixed_batches

MAIN = ("dg", "near", "random", "dense")
PROBES = ("switch", "dg-fixed", "near-fixed", "switch-fixed")
DEVELOP = (42, 73)
CONFIRM = (101, 137, 211, 307, 401)
BUDGET = int(376.5 * 1024**2)
SMOKE_BUDGET = 40 * (257 * 768 * 2 + 8)
K = 205


class TrainingRows:
    """A guarded view of the full cache or its first eight classes."""
    def __init__(self, cache, seed, smoke):
        self.source = cache
        self.rows = np.flatnonzero(cache.labels < (8 if smoke else 200))
        self.labels = cache.labels[self.rows]
        self.is_train = cache.is_train[self.rows]
        self.image_ids = cache.image_ids[self.rows]
        self.protocol = make_protocol(self.labels, self.is_train, 4 if smoke else 100,
                                      2 if smoke else 10, .2, seed)
        self.allowed = np.zeros(len(self.rows), bool)

    def stage(self, classes):
        self.allowed.fill(False)
        self.allowed[self.protocol.train_indices] = True
        self.allowed &= np.isin(self.labels, classes)
        return np.flatnonzero(self.allowed)

    def read(self, indices):
        if not self.allowed[indices].all():
            raise ValueError("Disk reads during training must be current-class training rows")
        return self.source.read(self.rows[indices])


def fingerprint(bank):
    if bank is None:
        return None
    h = hashlib.sha256(bank.labels)
    for start in range(0, len(bank), 64):
        x, _ = bank.read(np.arange(start, min(start + 64, len(bank))))
        h.update(x.numpy())
    return h.hexdigest()


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def stage_train(view, model, opt, bank, rng, extra_rng, step, mode, smoke):
    t = perf_counter()
    p = view.protocol
    rows = view.stage(p.stages[step])
    seen = sum(map(len, p.stages[:step + 1]))
    columns = torch.from_numpy(p.class_to_column)
    order = hashlib.sha256()
    losses, norms, updates = [], [], []
    draws = replay_draws = 0
    model.train()
    for epoch in range(2 if smoke else 10):
        batches = _fixed_batches(view, rows, bank, rng, 8 if smoke else 32)
        for x, y, ids, n in batches:
            order.update(ids.astype("<i8").tobytes())
            draws += n
            replay_draws += len(y) - n
            opt.zero_grad(set_to_none=True)
            r = F.softplus(model.dg_projection(model.descriptors(x.float())))
            if mode in ("near", "random"):
                r.retain_grad()
                z, extra = boundary_code(r, K, mode, extra_rng)
            else:
                z = model.compete(r)
            logits = model.classify(z)[:, :seen]
            targets = columns[y]
            loss = F.cross_entropy(logits[:n], targets[:n])
            if n < len(y):
                loss = (loss + F.cross_entropy(logits[n:], targets[n:])) / 2
            loss.backward()
            losses.append(loss.item())
            if mode in ("near", "random"):
                norms.append(r.grad.gather(1, extra).norm().item())
            with torch.no_grad():
                before = [w.clone() for w in model.dg_projection.parameters()]
                opt.step()
                updates.append(sum((w - v).norm().item() ** 2 for w, v in
                                   zip(model.dg_projection.parameters(), before)) ** .5)
    if bank is not None:
        bank.update(view, rows)
    return dict(stage=step+1, seen=seen, mode=mode, steps=len(losses), draws=draws,
                replay_draws=replay_draws, order=order.hexdigest(), loss=float(np.mean(losses)),
                bank_sha256=fingerprint(bank), bank_bytes=bank.used_bytes if bank is not None else 0,
                extra_grad=float(np.mean(norms)) if norms else 0.,
                projection_update=float(np.mean(updates)), seconds=perf_counter()-t,
                peak_rss_bytes=peak_bytes())


def split_hashes(view):
    p = view.protocol
    return {name: digest(np.column_stack((view.image_ids[idx], view.labels[idx])).astype("<i8"))
            for name, idx in (("train", p.train_indices), ("validation", p.validation_indices),
                              ("test", p.test_indices))}


def initial(view, seed, dense, replay, smoke, path, descriptor_source="full"):
    torch.manual_seed(seed)
    model = BirdClassifier(len(view.protocol.class_order), dg=not dense, descriptor_source=descriptor_source)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    rng = np.random.default_rng([seed, 1])
    bank = ReplayBuffer((257, 768), SMOKE_BUDGET if smoke else BUDGET, seed) if replay else None
    row = stage_train(view, model, opt, bank, rng, None, 0, "dense" if dense else "dg", smoke)
    # Keep this complete in-memory snapshot immutable. Each branch starts from a deep copy.
    state = torch.get_rng_state()
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), torch_rng=state,
                    shuffle=rng.bit_generator.state, stage=row, replay_seed=seed), path)
    print(seed, path.name, f"base loss {row['loss']:.5f}, {row['seconds']:.1f}s", flush=True)
    return model, opt, bank, rng, state, row


def branch(view, snapshot, seed, group, dest, smoke):
    dest.mkdir()
    start = perf_counter()
    model, opt, bank, rng, state, first = deepcopy(snapshot)
    torch.set_rng_state(state)
    extra_rng = torch.Generator().manual_seed(seed + 20500)
    mode = group.split("-")[0]
    fixed = group.endswith("-fixed")
    if mode == "switch":
        model.active_units = 2048
    if fixed:
        for name, param in model.named_parameters():
            if name.startswith(("descriptor_projection.", "input_norm.")) or name == "part_queries":
                param.requires_grad_(False)
                param.grad = None
    trainable = sum(w.numel() for w in model.parameters() if w.requires_grad)
    records = [first]
    for i in range(1, len(view.protocol.stages)):
        records.append(stage_train(view, model, opt, bank, rng, extra_rng, i, mode, smoke))
        torch.save(model.state_dict(), dest / f"stage-{i+1:02}.pt")
    assert int(opt.state[model.class_weights]["step"]) == sum(s["steps"] for s in records)
    if fixed:
        for n, w in model.named_parameters():
            if not w.requires_grad:
                assert torch.equal(w, snapshot[0].state_dict()[n])
    training_seconds = perf_counter()-start
    head = None
    if bank is not None:
        model.eval().zero_grad(set_to_none=True)
        codes = encode(model, len(bank), lambda idx: bank.read(idx)[0])
        targets = torch.from_numpy(view.protocol.class_to_column[bank.labels])
        assert np.all(np.bincount(targets.numpy()) == 5)
        orders = schedule(seed, len(bank), 2 if smoke else 20)
        head = fit(model, codes, targets, orders, seed, fresh=True)
        head["order"] = digest(orders)
        torch.save(model.state_dict(), dest/"fresh.pt")
    write(dest/"training.json", dict(seed=seed, group=group, base=first["mode"], trainable=trainable,
          active_units=model.active_units, stages=records, head=head, incremental_seconds=training_seconds,
          refit_seconds=perf_counter()-start-training_seconds, peak_rss_bytes=peak_bytes()))
    print(seed, group, f"done {perf_counter()-start:.1f}s", flush=True)


def run(cache, root, seed, smoke=False, replay=True, patch_only=False):
    root.mkdir(parents=True)
    view = TrainingRows(cache, seed, smoke)
    p = view.protocol
    groups = MAIN + PROBES if seed in DEVELOP and replay else MAIN
    descriptor_source = "patch-only" if patch_only else "full"
    pair_feature = "patch-mean" if patch_only else "cls"
    write(root/"run.json", dict(seed=seed, smoke=smoke, replay=replay, groups=groups,
          encoder_cache=cache.metadata, split_sha256=split_hashes(view), class_order=p.class_order.tolist(),
          stages=[s.tolist() for s in p.stages], device="cpu", torch_version=str(torch.__version__),
          threads=torch.get_num_threads(), torch_seed=seed, extra_seed=seed+20500,
          model=dict(feature_dim=768, descriptor_dim=128, local_queries=4, dg_width=2048, k=K,
                     logit_scale=16, descriptor_source=descriptor_source, extra_units=K, extra_scale=.25),
          pair_feature=pair_feature,
          optimizer=dict(name="AdamW", lr=.0003, weight_decay=.01, retain_across_stages=True),
          batch=8 if smoke else 32, epochs=2 if smoke else 10, replay_budget=(SMOKE_BUDGET if smoke else BUDGET) if replay else 0,
          head=dict(seed=seed+14007, lr=.0003, weight_decay=0, batch=32, epochs=2 if smoke else 20)))
    matched = None
    for base in ("dg", "dense"):
        source = initial(view, seed, base == "dense", replay, smoke, root/f"base-{base}.pt", descriptor_source)
        for group in groups:
            if (group == "dense") != (base == "dense"):
                continue
            branch(view, source, seed, group, root/group, smoke)
            data = json.loads((root/group/"training.json").read_text())
            check = [(s["order"], s["bank_sha256"], s["steps"], s["draws"], s["replay_draws"])
                     for s in data["stages"]]
            assert matched is None or matched == check
            matched = check
        del source


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("artifacts/cub-dinov2-b14"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, choices=DEVELOP+CONFIRM)
    ap.add_argument("--gate", type=Path, help="Development summary required for confirmation")
    ap.add_argument("--patch-only", action="store_true")
    args = ap.parse_args()
    c = FeatureCache(args.cache)
    assert len(c.class_names) == 200 and c.feature_dim == 768 and c.num_patches == 256
    ok = args.output/"smoke.json"
    smoke_record = dict(cache=c.metadata, passed=True)
    if args.patch_only:
        smoke_record["descriptor_source"] = "patch-only"
    if args.seed is None:
        for enabled in (False, True):
            run(c, args.output/("smoke-replay" if enabled else "smoke-no-replay"), 42, True, enabled,
                patch_only=args.patch_only)
        write(ok, smoke_record)
    else:
        assert json.loads(ok.read_text()) == smoke_record
        if args.seed in CONFIRM:
            gate = json.loads(args.gate.read_text())
            assert gate["split"] == "validation" and gate["pass_gate"]
            assert gate.get("descriptor_source", "full") == ("patch-only" if args.patch_only else "full")
        run(c, args.output/f"seed-{args.seed}", args.seed, patch_only=args.patch_only)
