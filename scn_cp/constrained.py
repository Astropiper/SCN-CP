"""Matched, short full-class updates on groups mined from a single training snapshot."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .pairwise import VARIANTS, match


@dataclass(frozen=True)
class Group:
    anchor: int
    a: int
    b: int
    error: bool
    margin: float
    reference: int | None
    neighbors: tuple[int, ...]
    random: tuple[int, ...]
    cosine: tuple[float, ...]

    @property
    def pair(self):
        return tuple(sorted((self.a, self.b)))


@dataclass(frozen=True)
class Rules:
    reference: bool = False
    balanced: bool = False
    margin: bool = False
    random: bool = False
    errors: bool = True


# All eight combinations share the same frozen group list. Two additional controls
# isolate random B sampling and the effect of training on correct cases alone.
ARMS = {
    "errors": Rules(),
    "reference": Rules(reference=True),
    "balanced": Rules(balanced=True),
    "ref_balanced": Rules(reference=True, balanced=True),
    "margin": Rules(margin=True),
    "ref_margin": Rules(reference=True, margin=True),
    "balanced_margin": Rules(balanced=True, margin=True),
    "all": Rules(reference=True, balanced=True, margin=True),
    "random": Rules(reference=True, balanced=True, margin=True, random=True),
    "margin_only": Rules(reference=True, balanced=True, margin=True, errors=False),
}


def mine(code, y, scores, seed, cutoff=.5, margin=2.):
    """Use the actual wrong prediction or the runner-up of a correct low-margin image."""
    if not 0 <= cutoff <= 1 or not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid similarity cutoff or logit margin")
    if scores.shape[1] < 2:
        return []
    ranking = np.argsort(-scores, axis=1, kind="stable")
    correct = ranking[:, 0] == y
    rivals = np.where(correct, ranking[:, 1], ranking[:, 0])
    delta = scores[np.arange(len(y)), y] - scores[np.arange(len(y)), rivals]
    # Draw the error controls first, in the same order as current_groups.
    order = np.r_[np.flatnonzero(~correct), np.flatnonzero(correct & (delta <= margin))]
    chosen = [(float(delta[i]), int(i), int(rivals[i])) for i in order]
    rng = np.random.default_rng([seed, 917])
    groups = []
    for i, b, nb, gap, cos in match(code, y, chosen, VARIANTS["G"], rng):
        nb = nb[cos > cutoff]
        if not len(nb):
            continue
        own = np.flatnonzero(correct & (y == y[i]))
        own = own[own != i]
        ref = int(own[(code[own] @ code[i]).argmax()]) if len(own) else None
        random = rng.choice(np.flatnonzero(y == b), len(nb), replace=False)
        groups.append(Group(i, int(y[i]), b, not bool(correct[i]), gap, ref,
                            tuple(nb.tolist()), tuple(random.tolist()), tuple(cos[:len(nb)].tolist())))
    return groups


def schedule(groups, rules, seed, steps=5, cap=2):
    """Equal weight per unordered species pair, rotating through its anchors without replacement."""
    if cap < 1 or steps < 1:
        raise ValueError("Steps and cap must be positive")
    by_pair = defaultdict(list)
    for j, group in enumerate(groups):
        if (rules.errors if group.error else rules.margin):
            by_pair[group.pair].append(j)
    if not by_pair:
        return []
    n = sum(map(len, by_pair.values()))
    for (a, b), ids in by_pair.items():
        np.random.default_rng([seed, 918, a, b]).shuffle(ids)
    batches = []
    for step in range(steps):
        batch = {}
        for ids in by_pair.values():
            if rules.balanced:
                size = min(cap, len(ids))
                for k in range(size):
                    batch[ids[(step*size+k) % len(ids)]] = 1 / (len(by_pair)*size)
            else:
                batch.update(dict.fromkeys(ids, 1/n))
        batches.append(dict(sorted(batch.items())))
    return batches


def sample_weights(groups, batch, rules):
    """Both species carry half the loss. The correct A reference shares the anchor's half."""
    weights = defaultdict(float)
    draws = 0
    for j, weight in batch.items():
        g = groups[j]
        own = [g.anchor]
        if rules.reference and g.reference is not None:
            own.append(g.reference)
        other = g.random if rules.random else g.neighbors
        for side in (own, other):
            draws += len(side)
            for i in side:
                weights[i] += .5*weight/len(side)
    rows = sorted(weights)
    return rows, [weights[i] for i in rows], draws


def refine(model, x, y, groups, rules, seed, *, steps=5, cap=2, lr=.00015):
    """One optimizer step per round. Repeated rows need only one deterministic forward pass."""
    batches = schedule(groups, rules, seed, steps, cap)
    stats = dict(steps=len(batches), parameters=0, draws=0, forwards=0, batches=[])
    if not batches:
        return stats
    model.eval().requires_grad_(False)
    model.dg_projection.requires_grad_(True)
    model.class_weights.requires_grad_(True)
    params = list(model.dg_projection.parameters())
    opt = torch.optim.AdamW([dict(params=params, weight_decay=.01),
                             dict(params=[model.class_weights], weight_decay=0.)], lr=lr)
    stats["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    target = torch.as_tensor(y, dtype=torch.long, device=x.device)
    for batch in batches:
        rows, weights, draws = sample_weights(groups, batch, rules)
        opt.zero_grad(set_to_none=True)
        code = model.compete(F.softplus(model.dg_projection(x[rows])))
        ce = F.cross_entropy(model.classify(code), target[rows], reduction="none")
        loss = ce @ ce.new_tensor(weights)
        loss.backward()
        opt.step()
        stats["draws"] += draws
        stats["forwards"] += len(rows)
        stats["batches"].append(dict(groups=batch, loss=float(loss.detach())))
    return stats
