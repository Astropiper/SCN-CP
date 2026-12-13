"""Bounded second phase: differentiate weak class pairs using population support."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .runtime import transfer_tokens


def add_arguments(parser):
    parser.add_argument("--discrimination", choices=("off", "ce", "rare", "group"), default="off",
                        help="After each stage's ordinary training, refine its projection only.")
    parser.add_argument("--discrimination-rounds", type=int, default=10)
    parser.add_argument("--discrimination-pairs", type=int, default=25)
    parser.add_argument("--discrimination-lr", type=float, default=1.5e-4)
    parser.add_argument("--discrimination-error", type=float, default=.10)
    parser.add_argument("--discrimination-gain", type=float, default=.02)
    parser.add_argument("--rare-weight", type=float, default=.15)
    parser.add_argument("--reentry-weight", type=float, default=.15)


def validate(args):
    if args.discrimination == "off":
        return
    if args.validation_fraction <= 0:
        raise ValueError("Two-phase training needs a nonempty validation split.")
    if min(args.discrimination_rounds, args.discrimination_pairs) < 1:
        raise ValueError("Discrimination rounds and pair count must be positive.")
    if not 0 <= args.discrimination_error <= 1:
        raise ValueError("Discrimination error target must be in [0, 1].")
    if not all(np.isfinite(v) and v > 0 for v in (args.discrimination_gain, args.discrimination_lr)):
        raise ValueError("Discrimination gain and learning rate must be finite and positive.")
    if not all(np.isfinite(v) and v >= 0 for v in (args.rare_weight, args.reentry_weight)):
        raise ValueError("Population loss weights must be finite and nonnegative.")


@torch.no_grad()
def support(response, k):
    """The dense control measures the same top-k ranks but keeps every unit in its code."""
    indices = response.topk(k, dim=1, sorted=False).indices
    return torch.zeros_like(response).scatter_(1, indices, 1.)


def _rarity(winners, own, n, cutoff):
    # Small replay sets provide weaker evidence of rarity.
    return winners * (1 - own / cutoff).clamp(0, 1) * n / (n + 5)


def population_weights(winners, totals, counts, labels, opponents):
    """Reliability-weighted evidence. Exclude the anchor from its own class frequency."""
    n = counts[labels, None] - 1
    m = counts[opponents, None]
    own = (totals[labels] - winners) / n.clamp_min(1)
    rival = totals[opponents] / m.clamp_min(1)
    rare = _rarity(winners, own, n, .20)
    selective = (own - rival - .15).clamp_min(0) * (own >= .30).float()
    reliability = torch.minimum(n, m)
    reenter = (1 - winners) * selective * reliability / (reliability + 5)
    return rare, reenter


def _rank_offset(response, k):
    # The rank threshold is fixed during this step. A subthreshold unit receives
    # a gradient directly from its pre-mask value, even when hard top-k blocks CE.
    threshold = response.detach().topk(k, dim=1).values[:, -1:]
    return (response - threshold) / .20


def _suppression(offset, rare, k):
    return (rare * F.softplus(offset)).sum(1) / k


def population_loss(response, rare, reenter, k):
    offset = _rank_offset(response, k)
    suppress = _suppression(offset, rare, k)
    recruit = (reenter * F.softplus(-offset)).sum(1) / k
    return suppress.mean(), recruit.mean()


@dataclass
class RareActivationStats:
    """Top-k counts from one epoch-start pass over the available training pool."""

    winners: torch.Tensor
    totals: torch.Tensor
    counts: torch.Tensor

    @classmethod
    @torch.no_grad()
    def measure(cls, model, cache, rows, replay, columns, seen, device, batch_size):
        width = model.dg_projection.out_features
        replay_size = len(replay) if replay is not None else 0
        # Training uses nonnegative cache IDs and -1 - replay IDs.
        winners = torch.empty((len(cache.labels) + replay_size, width), dtype=torch.bool, device=device)
        totals = torch.zeros((seen, width), device=device)
        counts = torch.zeros(seen, device=device)

        def count(row_ids, tokens, labels):
            indices = torch.as_tensor(row_ids, device=device)
            targets = columns[labels.to(device)]
            mask = support(model.responses(transfer_tokens(tokens, device)), model.active_units)
            winners[indices] = mask.bool()
            totals.index_add_(0, targets, mask)
            counts.index_add_(0, targets, torch.ones_like(targets, dtype=counts.dtype))

        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            count(batch, cache.read(batch), torch.from_numpy(cache.labels[batch]))
        for offset in range(0, replay_size, batch_size):
            batch = np.arange(offset, min(offset + batch_size, replay_size))
            tokens, labels = replay.read(batch)
            count(-1 - batch, tokens, labels)
        return cls(winners, totals, counts)

    def penalty(self, response, embeddings, targets, row_ids, k, cutoff):
        indices = torch.as_tensor(row_ids, device=response.device)
        n = self.counts[targets, None] - 1
        own = (self.totals[targets] - self.winners[indices].to(response.dtype)) / n.clamp_min(1)
        # Use the batch's current winners with the class frequencies fixed at epoch start.
        live = embeddings.detach().ne(0)
        rare = _rarity(live, own, n, cutoff)
        return _suppression(_rank_offset(response, k), rare, k).mean()


def weak_pairs(scores, y, seen, limit):
    """Rank by bidirectional mean binary log loss on the available training pool."""
    groups = [np.flatnonzero(y == c) for c in range(seen)]
    risk = np.zeros((seen, seen), dtype=np.float64)
    valid = []
    for c, rows in enumerate(groups):
        if len(rows) >= 2:
            values = scores[rows]
            risk[c] = np.logaddexp(0., values - values[:, c, None]).mean(0)
            valid.append(c)
    pairs = [(a, b) for i, a in enumerate(valid) for b in valid[i+1:]]
    pairs.sort(key=lambda p: -(risk[p] + risk[p[::-1]]))
    return pairs[:limit], groups


@torch.no_grad()
def _inputs(model, cache, rows, device, replay=None):
    parts = []
    for i in range(0, len(rows), 48):
        batch = rows[i:i+48]
        tokens = cache.read(batch) if replay is None else replay.read(batch)[0]
        parts.append(model.descriptors(transfer_tokens(tokens, device)))
    return torch.cat(parts)


@torch.no_grad()
def _score(model, x, seen):
    response = F.softplus(model.dg_projection(x))
    code = model.compete(response)
    return code, model.classify(code)[:, :seen].cpu().numpy()


def _validation(model, x, y, pairs, seen, old):
    code, scores = _score(model, x, seen)
    correct = scores.argmax(1) == y
    # Only validation statistics are used to stop/select; gradients use training rows only.
    chosen = sorted({c for pair in pairs for c in pair})
    rows = {c: np.flatnonzero(y == c) for c in chosen}
    code = code.cpu().numpy()
    centers = {c: code[idx].mean(0) for c, idx in rows.items()}
    within = {c: (len(idx) * (centers[c] @ centers[c]) - 1) / (len(idx) - 1)
              for c, idx in rows.items()}
    errors, gaps = [], []
    for a,b in pairs:
        idx = np.r_[rows[a], rows[b]]
        errors.append(np.mean((scores[idx,a] >= scores[idx,b]) != (y[idx] == a)))
        gaps.append(.5 * (within[a] + within[b]) - centers[a] @ centers[b])
    return dict(error=float(np.mean(errors)), gap=float(np.mean(gaps)), top1=float(correct.mean()),
                old=float(correct[y < old].mean()) if old else None, new=float(correct[y >= old].mean()))


def _acceptable(v, start):
    return (v["top1"] >= start["top1"] - .01 and v["new"] >= start["new"] - .02
            and (start["old"] is None or v["old"] >= start["old"] - .02))


def _quality(v):
    return (-v["error"], v["gap"], v["top1"])


def refine(model, cache, protocol, rows, replay, seen, old, device, args, stage):
    """Only current training images and the in-budget replay buffer supply gradients."""
    model.eval()
    cols = protocol.class_to_column
    x = _inputs(model, cache, rows, device)
    y = cols[cache.labels[rows]]
    if replay is not None and len(replay):
        x = torch.cat([x, _inputs(model, cache, np.arange(len(replay)), device, replay)])
        y = np.r_[y, cols[replay.labels]]
    _, train_scores = _score(model, x, seen)
    pairs, groups = weak_pairs(train_scores, y, seen, args.discrimination_pairs)
    val = protocol.validation_indices
    val = val[cols[cache.labels[val]] < seen]
    vy = cols[cache.labels[val]]
    sizes = np.bincount(vy, minlength=seen)
    if not pairs or any(sizes[c] < 2 for pair in pairs for c in pair) or not np.any(vy >= old) or (old and not np.any(vy < old)):
        return dict(stop_reason="insufficient_support", rounds=[], selected_round=0)
    vx = _inputs(model, cache, val, device)
    start = _validation(model, vx, vy, pairs, seen, old)
    info = dict(pairs=[[int(protocol.class_order[c]) for c in pair] for pair in pairs],
                available_samples=[len(g) for g in groups], initial=start, selected_round=0,
                stop_reason="round_limit", rounds=[])
    if start["error"] <= args.discrimination_error:
        info["stop_reason"] = "already_accurate"
        return info

    k = max(1, round(model.dg_projection.out_features * args.active_fraction))
    rng = np.random.default_rng([args.seed, 91, stage])
    params = list(model.dg_projection.parameters())
    opt = torch.optim.AdamW(params, lr=args.discrimination_lr, weight_decay=.01)
    best = start
    best_state = deepcopy(model.dg_projection.state_dict())
    counts = torch.tensor([len(g) for g in groups], device=device, dtype=torch.float32)
    labels = torch.from_numpy(y).to(device)
    # Cache frozen features and refresh all class frequency counts at each round.
    relevant = np.unique(np.concatenate([groups[c] for pair in pairs for c in pair]))
    ix = torch.from_numpy(relevant).to(device)
    for epoch in range(1, args.discrimination_rounds + 1):
        with torch.no_grad():
            masks = support(F.softplus(model.dg_projection(x)), k)
            # Every row contributes exactly once, independently of pair sampling.
            totals = F.one_hot(labels, seen).float().T @ masks
        draws = []
        for a,b in pairs:
            n = min(4, len(groups[a]), len(groups[b]))
            for c, other in ((a,b),(b,a)):
                draws.extend((int(i), other) for i in rng.choice(groups[c], n, replace=False))
        draws = rng.permutation(np.array(draws))
        losses = []
        for offset in range(0, len(draws), args.batch_size):
            sample = torch.from_numpy(draws[offset:offset+args.batch_size].copy()).to(device)
            indices, rivals = sample[:,0], sample[:,1]
            target = labels[indices]
            rare, recruit = population_weights(masks[indices], totals, counts, target, rivals)
            model.zero_grad(set_to_none=True)
            response = F.softplus(model.dg_projection(x[indices]))
            logits = model.classify(model.compete(response))[:, :seen]
            ce = F.cross_entropy(logits, target)
            penalty, bonus = population_loss(response, rare, recruit, k)
            loss = ce
            if args.discrimination in ("rare", "group"):
                loss = loss + args.rare_weight * penalty
            if args.discrimination == "group":
                loss = loss + args.reentry_weight * bonus
            loss.backward(inputs=params)
            opt.step()
            losses.append(torch.stack([v.detach() for v in (ce, penalty, bonus)]) * len(sample))
        with torch.no_grad():
            new = support(F.softplus(model.dg_projection(x[ix])), k)
            prev = masks[ix]
            restored = new * (1 - prev)
            other_count = (counts[labels[ix],None] - 1).clamp_min(1)
            consistent = ((totals[labels[ix]] - prev) / other_count >= .30).float()
            entered, supported = torch.stack([restored.sum(1).mean(), (restored * consistent).sum(1).mean()]).tolist()
        ce, penalty, bonus = (torch.stack(losses).sum(0) / len(draws)).tolist()
        v = _validation(model, vx, vy, pairs, seen, old)
        safe = _acceptable(v, start)
        info["rounds"].append(dict(validation=v, accepted_by_guard=safe, samples=len(draws), steps=len(losses),
                                   ce=ce, rare_penalty=penalty, reentry_penalty=bonus,
                                   units_entered=entered, supported_entries=supported))
        if safe and _quality(v) > _quality(best):
            best, best_state = v, deepcopy(model.dg_projection.state_dict())
            info["selected_round"] = epoch
        if safe and v["error"] <= args.discrimination_error:
            info["stop_reason"] = "error_target"
            break
        if safe and v["gap"] >= start["gap"] + args.discrimination_gain and v["error"] <= start["error"]:
            info["stop_reason"] = "gap_target"
            break
    model.dg_projection.load_state_dict(best_state)
    info["selected"] = best
    return info
