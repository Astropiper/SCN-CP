"""Refine a shared cosine classifier on individual training errors after each stage."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .discrimination import _inputs, _score


@dataclass(frozen=True)
class Variant:
    scope: str
    sampling: str
    k: int
    binary: float = 1.
    ce: float = 0.


VARIANTS = {
    "A": Variant("projection", "random", 3),
    "B": Variant("both", "random", 3),
    "C": Variant("both", "nearest", 1),
    "D": Variant("both", "nearest", 3),
    "E": Variant("both", "nearest", 3, ce=1.),
    "F": Variant("head", "nearest", 3, ce=1.),
    "G": Variant("both", "nearest", 3, binary=0., ce=1.),
}


def add_arguments(parser):
    # Suppressing unused options keeps pre-existing run manifests compatible.
    from argparse import SUPPRESS
    parser.add_argument("--pair-refinement", choices=VARIANTS, default=SUPPRESS,
                        help="Error-based second phase (A-G, see README). Off unless specified.")


def settings(key):
    return dict(**asdict(VARIANTS[key]), anchors=64, batch_events=8, rounds=5,
                lr=1.5e-4, optimizer="AdamW", projection_decay=.01, head_decay=0.,
                selection="smallest signed margin per distinct training row, then global",
                refresh="once after ordinary training, before refinement")


class ErrorHistory:
    """Training batch IDs are cache rows for new data and -1-buffer offset for replay."""
    def __init__(self):
        self.mistakes = set()
        self.count = 0

    @torch.no_grad()
    def observe(self, rows, logits, targets):
        predicted = logits.argmax(dim=1)
        wrong = predicted != targets
        failures = torch.stack((torch.arange(len(rows), device=logits.device), predicted), 1)[wrong]
        for i, b in failures.cpu().tolist():
            self.mistakes.add((int(rows[i]), b))
            self.count += 1


def candidates(history, ids, y, scores, limit):
    """Recheck all past mistakes against their original rivals; include current errors."""
    index = {int(row): i for i, row in enumerate(ids)}
    available = set(y.tolist())
    events = {(index[row], b) for row, b in history.mistakes if b in available}
    predicted = scores.argmax(1)
    events.update((i, int(b)) for i, b in enumerate(predicted) if b != y[i] and b in available)
    best = {}
    for i, b in events:
        a = int(y[i])
        if b == a:
            raise ValueError("Anchor label and rival must differ")
        rank = (float(scores[i, a]-scores[i, b]), i, b)
        if i not in best or rank < best[i]:
            best[i] = rank
    return sorted(best.values())[:limit]


def match(code, y, chosen, variant, rng):
    """Mine within B using the actual normalized readout, without updating it."""
    groups = {b: np.flatnonzero(y == b) for _, _, b in chosen}
    triplets = []
    for margin, i, b in chosen:
        pool = groups[b]
        similarity = code[pool] @ code[i]
        k = min(variant.k, len(pool))
        if variant.sampling == "random":
            which = rng.choice(len(pool), size=k, replace=False)
        else:
            which = np.argsort(-similarity, kind="stable")[:k]
        triplets.append((i, b, pool[which], margin, similarity[which]))
    return triplets


def current_groups(code, y, scores, threshold, k, rng):
    """Pair remaining errors with similar rivals and size-matched random controls."""
    if not 0 <= threshold <= 1 or k < 1:
        raise ValueError("Expected a cosine cutoff in [0, 1] and a positive group size")
    nearest, random = [], []
    for i, b in enumerate(scores.argmax(1)):
        if b == y[i]:
            continue
        pool = np.flatnonzero(y == b)
        similarity = code[pool] @ code[i]
        which = np.argsort(-similarity, kind="stable")[:k]
        which = which[similarity[which] > threshold]
        if not len(which):
            continue
        control = rng.choice(len(pool), len(which), replace=False)
        margin = float(scores[i, y[i]] - scores[i, b])
        for events, indices in ((nearest, which), (random, control)):
            events.append((i, int(b), pool[indices], margin, similarity[indices]))
    return nearest, random


def _balanced(values, valid):
    """One A and up to k B images per event. Each side carries half the weight."""
    b_mean = (values[:, 1:] * valid).sum(1) / valid.sum(1)
    return .5 * (values[:, 0] + b_mean).mean()


def _binary(pair, valid):
    margin = pair[:, :, 0] - pair[:, :, 1]
    return _balanced(F.softplus(torch.cat((-margin[:, :1], margin[:, 1:]), dim=1)), valid)


def objectives(scores, a, b, valid):
    # scores is [events, 1+k, seen]. Padded B positions receive zero weight.
    columns = torch.stack([a, b], dim=1)[:, None, :].expand(-1, scores.shape[1], -1)
    pair = scores.gather(2, columns)
    binary = _binary(pair, valid)
    labels = torch.cat((a[:, None], b[:, None].expand_as(valid)), dim=1)
    ce = _balanced(F.cross_entropy(scores.transpose(1, 2), labels, reduction="none"), valid)
    return binary, ce


class PairHeads(torch.nn.Module):
    """One temporary cosine head per unordered pair, initialized from the source head."""

    def __init__(self, model, classes):
        super().__init__()
        canonical, order = classes.sort(dim=1)
        pairs, index = canonical.unique(dim=0, return_inverse=True)
        self.weights = torch.nn.Parameter(model.class_weights.detach()[pairs].clone())
        # Both A->B and B->A use the same weights, reordered with the anchor first.
        self.register_buffer("rows", 2 * index[:, None] + order)
        self.scale = model.logit_scale

    def forward(self, codes, batch):
        directions = F.normalize(self.weights.flatten(0, 1)[self.rows[batch]], dim=-1)
        return self.scale * torch.bmm(codes, directions.transpose(1, 2))


def optimize(model, x, y, seen, events, cfg, rng):
    device = x.device
    indices = np.zeros((len(events), cfg["k"]+1), dtype=np.int64)
    valid = np.zeros((len(events), cfg["k"]), dtype=bool)
    for j, (i, b, neighbors, _, _) in enumerate(events):
        indices[j] = [i, *neighbors, *([neighbors[0]] * (cfg["k"]-len(neighbors)))]
        valid[j, :len(neighbors)] = True
    rows = torch.from_numpy(indices).to(device)
    mask = torch.from_numpy(valid).to(device)
    classes = torch.from_numpy(y[indices[:, :2]]).to(device)
    groups = []
    auxiliary = None
    if cfg["scope"] != "head":
        groups.append(dict(params=list(model.dg_projection.parameters()), weight_decay=cfg["projection_decay"]))
    if cfg["scope"] == "auxiliary":
        if cfg["ce"] or cfg["binary"] != 1:
            raise ValueError("Temporary heads require the pure binary objective")
        auxiliary = PairHeads(model, classes)
        groups.append(dict(params=list(auxiliary.parameters()), weight_decay=cfg["head_decay"]))
    elif cfg["scope"] != "projection":
        # No decay on the head: future and uninvolved binary-only rows must stay fixed.
        groups.append(dict(params=[model.class_weights], weight_decay=cfg["head_decay"]))
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    size = cfg["batch_events"]
    losses, usage = [], np.zeros(len(events), dtype=int)
    for _ in range(cfg["rounds"]):
        # Smaller pools cycle, preserving the number of updates and anchor exposures.
        order = np.resize(rng.permutation(len(events)), cfg["anchors"])
        usage += np.bincount(order, minlength=len(events))
        for start in range(0, len(order), size):
            batch = torch.from_numpy(order[start:start+size]).to(device)
            opt.zero_grad(set_to_none=True)
            response = F.softplus(model.dg_projection(x[rows[batch].flatten()]))
            codes = model.compete(response)
            if auxiliary is not None:
                pair = auxiliary(codes.reshape(len(batch), cfg["k"]+1, -1), batch)
                loss = binary = _binary(pair, mask[batch])
                ce = binary.new_zeros(())
            else:
                logits = model.classify(codes)[:, :seen]
                binary, ce = objectives(logits.reshape(len(batch), -1, seen),
                                        classes[batch, 0], classes[batch, 1], mask[batch])
                loss = cfg["binary"]*binary + cfg["ce"]*ce
            loss.backward(inputs=params)
            opt.step()
            losses.append(torch.stack([binary.detach(), ce.detach()]))
    means = torch.stack(losses).mean(0).tolist()
    return dict(steps=len(losses), parameters=sum(p.numel() for p in params),
                binary_loss=means[0], ce_loss=means[1] if auxiliary is None else None, exposures=usage.tolist())


def refine(model, cache, rows, replay, protocol, seen, device, cfg, history, seed, stage):
    model.eval()
    ids = rows.copy()
    labels = cache.labels[rows]
    x = _inputs(model, cache, rows, device)
    if replay is not None and len(replay):
        offsets = np.arange(len(replay))
        ids = np.r_[ids, -1-offsets]
        labels = np.r_[labels, replay.labels]
        x = torch.cat([x, _inputs(model, cache, offsets, device, replay)])
    y = protocol.class_to_column[labels]
    code, scores = _score(model, x, seen)
    chosen = candidates(history, ids, y, scores, cfg["anchors"])
    stats = dict(ordinary_errors=history.count, distinct_errors=len(history.mistakes),
                 pool_size=len(ids), remaining_errors=int((scores.argmax(1) != y).sum()),
                 steps=0, draws=0, replay_draws=0, events=[])
    if not chosen:
        return stats
    sampling, shuffle = [np.random.default_rng([seed, stage, 173, n]) for n in (0, 1)]
    events = match(code.cpu().numpy(), y, chosen, VARIANTS[cfg["variant"]], sampling)
    stats.update(optimize(model, x, y, seen, events, cfg, shuffle))
    _, after = _score(model, x, seen)
    for (i, b, neighbors, margin, sim), count in zip(events, stats.pop("exposures")):
        batch_ids = ids[np.r_[i, neighbors]]
        stats["events"].append(dict(rows=batch_ids.tolist(), a=int(labels[i]),
                                    b=int(protocol.class_order[b]), similarity=sim.tolist(),
                                    margin_before=margin, margin_after=float(after[i, y[i]]-after[i, b]),
                                    wrong_before=bool(scores[i].argmax() != y[i]),
                                    wrong_after=bool(after[i].argmax() != y[i]), exposures=count))
        stats["draws"] += len(batch_ids)*count
        stats["replay_draws"] += int((batch_ids < 0).sum())*count
    return stats
