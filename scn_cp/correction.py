"""One optional, error-triggered cross-entropy step after an ordinary minibatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .features import FeatureCache
from .model import BirdClassifier
from .replay import ReplayBuffer
from .runtime import transfer_tokens


def control_schedule(path: Path, run: dict) -> list:
    """Use training events only. No validation or test score determines the schedule."""
    reference = json.loads((path / "run.json").read_text())
    args = run["arguments"]
    if args["adaptive_stopping"] or args["adaptive_sampling"]:
        raise ValueError("Matched controls require fixed sampling and fixed epochs.")
    ignored = {"command", "output", "random_control_from", "evaluate_on", "pair_count", "device"}
    for key, value in args.items():
        if key not in ignored and reference["arguments"].get(key) != value:
            raise ValueError(f"Control run differs from reference in {key}.")
    if reference["arguments"].get("random_control_from") is not None:
        raise ValueError("Choose a targeted correction run as the control reference.")
    for key in ("device", "encoder_cache", "class_order", "stages", "model_args"):
        if reference[key] != run[key]:
            raise ValueError(f"Control run differs from reference in {key}.")
    return json.loads((path / "correction_schedule.json").read_text())


class CorrectionStage:
    """Own a separate optimizer and RNG, leaving ordinary draws and Adam moments untouched."""

    def __init__(
        self, model: BirdClassifier, cache: FeatureCache, train_indices: np.ndarray,
        replay: ReplayBuffer | None, order: np.ndarray, seen: int, rng: np.random.Generator,
        scope: str, lr: float, weight_decay: float, per_class: int,
    ):
        self.model = model
        self.cache = cache
        self.replay = replay
        self.order = order
        self.seen = seen
        self.rng = rng
        self.n = per_class
        self.params = list((model.dg_projection if scope == "projection" else model).parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)
        # As in _fixed_batches, row r >= 0 is current, -1-r is a replay buffer offset.
        self.rows = {}
        self.by_source = {False: [], True: []}
        labels = cache.labels[train_indices]
        for label in np.unique(labels):
            self.rows[int(label)] = train_indices[labels == label]
        if replay is not None:
            old = replay.labels
            for label in np.unique(old):
                self.rows[int(label)] = -1 - np.flatnonzero(old == label)
        self.rows = {c: rows for c, rows in self.rows.items() if len(rows) >= per_class}
        for c, rows in self.rows.items():
            self.by_source[bool(rows[0] < 0)].append(c)
        self.columns = np.argsort(order)
        self.start_epoch()

    def start_epoch(self, events: list | None = None):
        self.schedule = None if events is None else {i: (a, b) for i, a, b in events}
        self.events = []
        self.stats = []
        self.batches_with_errors = 0
        self.unavailable = 0

    def _choose(self, batch, logits, labels, row_ids):
        if self.schedule is not None:
            pair = self.schedule.get(batch)
            if pair is None:
                return None
            # Match the number of old/new draws and the 2-class structure, not the errors.
            sources = [bool(self.rows[c][0] < 0) for c in pair]
            a = int(self.rng.choice(self.by_source[sources[0]]))
            b = int(self.rng.choice([c for c in self.by_source[sources[1]] if c != a]))
            return a, b, int(self.rng.choice(self.rows[a]))

        pred = self.order[logits.detach().argmax(dim=1).cpu().numpy()]
        truth = labels.numpy()
        wrong = np.flatnonzero(pred != truth)
        if not len(wrong):
            return None
        self.batches_with_errors += 1
        for i in self.rng.permutation(wrong):
            a, b = int(truth[i]), int(pred[i])
            if a in self.rows and b in self.rows:
                return a, b, int(row_ids[i])
        self.unavailable += 1
        return None

    def _read(self, rows):
        if rows[0] >= 0:
            return self.cache.read(rows)
        assert self.replay is not None
        return self.replay.read(-1 - rows)[0]

    def step(self, batch, logits, labels, row_ids):
        chosen = self._choose(batch, logits, labels, row_ids)
        if chosen is None:
            return
        a, b, anchor = chosen
        others = self.rows[a][self.rows[a] != anchor]
        a_rows = np.r_[anchor, self.rng.choice(others, self.n - 1, replace=False)]
        b_rows = self.rng.choice(self.rows[b], self.n, replace=False)
        data = torch.cat((self._read(a_rows), self._read(b_rows)))
        tokens = transfer_tokens(data, logits.device)
        targets = torch.from_numpy(np.repeat(self.columns[[a, b]], self.n)).to(logits.device)
        self.model.zero_grad(set_to_none=True)
        before = self.model.encode(tokens)
        scores = self.model.classify(before)[:, :self.seen]
        loss = F.cross_entropy(scores, targets)
        # Restrict gradient accumulation as well as optimizer updates to the chosen scope.
        loss.backward(inputs=self.params)
        self.optimizer.step()
        self.events.append([batch, a, b])
        with torch.no_grad():
            after = self.model.encode(tokens)
            updated = self.model.classify(after)[:, :self.seen]
            pre = scores[0].argmax() == targets[0]
            post = updated[0].argmax() == targets[0]
            values = [loss.detach(), pre.float(), post.float(), (~pre & post).float()]
            k = self.model.active_units
            if k < before.shape[1]:
                m0, m1 = before.gt(0).float(), after.gt(0).float()
                values.append(1 - (m0[0] * m1[0]).sum() / k)
                for mask in (m0, m1):
                    shared = (mask[0] * mask[1:]).sum(dim=1) / k
                    values.extend((shared[:self.n - 1].mean(), shared[self.n - 1:].mean()))
            self.stats.append(torch.stack(values))

    def summary(self):
        result = {"steps": len(self.events), "draws": 2 * self.n * len(self.events),
                  "replay_draws": self.n * sum(int(self.rows[c][0] < 0)
                                               for _, a, b in self.events for c in (a, b))}
        if self.schedule is None:
            result.update(batches_with_errors=self.batches_with_errors, skipped_unavailable=self.unavailable)
        elif len(self.schedule) != len(self.events):
            raise ValueError("Control reference has steps beyond the current epoch.")
        if self.stats:
            keys = ("loss", "anchor_correct_before", "anchor_correct_after", "anchor_fixed",
                    "anchor_support_replaced", "within_before", "between_before", "within_after", "between_after")
            result.update(zip(keys, torch.stack(self.stats).mean(0).tolist()))
        return result
