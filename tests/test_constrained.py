"""Training-only group mining, pair budgets and sample weights."""
import unittest
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scn_cp.constrained import ARMS, Group, mine, refine, sample_weights, schedule
from scn_cp.model import BirdClassifier
from scn_cp.pairwise import current_groups
from scn_cp.train import _save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from control_margin import swap


def event(i, a, b, error=True):
    return Group(i, a, b, error, -1. if error else 1., 7, (8, 9), (9, 10), (.8, .7))


class ConstrainedGroups(unittest.TestCase):
    def test_base_checkpoint_contains_only_seen_weights_and_preserves_source(self):
        cfg = dict(num_classes=4, feature_dim=4, dg_width=16, descriptor_dim=4, local_queries=1)
        model = BirdClassifier(**cfg)
        run = dict(model_args=cfg, class_order=[3, 1, 0, 2], class_names=list("DBAC"),
                   format_version=1, encoder_cache={})
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"base.pt"
            _save_checkpoint(path, model, run, 2)
            base = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(base["class_order"], [3, 1])
        self.assertEqual(base["class_names"], ["D", "B"])
        self.assertEqual(cfg["num_classes"], 4)
        restored = BirdClassifier(**base["model_args"])
        restored.load_state_dict(base["model_state_dict"])
        tokens = torch.randn(4, 5, 4)
        torch.testing.assert_close(restored(tokens), model(tokens)[:, :2])

    def test_matched_control_keeps_anchors_distinct_and_rivals_fixed(self):
        groups = [event(0, 0, 1), event(1, 0, 1, False), event(2, 0, 1, False)]
        y = np.array([0, 0, 0, 0, 1, 1])
        correct = np.array([False, True, True, True, True, True])
        swapped = swap(groups, y, correct, 42, 1)
        self.assertEqual(swapped[0], groups[0])
        self.assertEqual(len({g.anchor for g in swapped}), 3)
        for a, b in zip(groups[1:], swapped[1:]):
            self.assertTrue(correct[b.anchor] and y[b.anchor] == a.a)
            self.assertEqual(a.neighbors, b.neighbors)

    def test_correct_references_and_runner_up_exclude_self_and_unavailable_species(self):
        code = np.array([[1., 0.], [.8, .6], [1., 0.], [.5, .75**.5], [0., 1.]])
        y = np.array([0, 0, 1, 1, 2])
        scores = np.array([[2., 4., 0., 1.], [5., 3., 1., 2.], [0., 5., 0., 1.],
                           [1., 3., 0., 2.], [0., 1., 2., 3.]])
        groups = mine(code, y, scores, 42)
        self.assertEqual([g.anchor for g in groups], [0, 1])
        wrong, right = groups
        self.assertEqual((wrong.reference, wrong.neighbors, wrong.error), (1, (2,), True))
        self.assertEqual((right.reference, right.b, right.margin, right.error), (None, 1, 2., False))
        old = current_groups(code, y, scores, .5, 3, np.random.default_rng([42, 917]))
        self.assertEqual(list(wrong.random), old[1][0][2].tolist())
        self.assertEqual(mine(code, y, scores, 42, margin=1.), [wrong])

    def test_pair_cap_combines_reverse_directions_and_rotates(self):
        groups = [event(i, i % 2, 1-i % 2) for i in range(5)] + [event(5, 0, 2), event(6, 1, 2, False)]
        batches = schedule(groups, ARMS["balanced"], 42)
        self.assertEqual(batches, schedule(groups, ARMS["balanced"], 42))
        for batch in batches:
            self.assertEqual(len(batch), 3)
            self.assertEqual(batch[5], .5)
            self.assertAlmostEqual(sum(batch.values()), 1.)
        usage = Counter(i for batch in batches for i in batch)
        self.assertEqual([usage[i] for i in range(5)], [2]*5)
        self.assertNotIn(6, usage)
        self.assertEqual(schedule(groups, ARMS["margin_only"], 42), [{6: 1.}]*5)
        self.assertEqual(schedule(groups[-1:], ARMS["errors"], 42), [])
        self.assertIn(6, schedule(groups, ARMS["all"], 42)[0])

    def test_two_sides_and_duplicate_rows(self):
        g = [event(0, 0, 1), event(1, 0, 1)]
        idx, weights, draws = sample_weights(g, {0:.5, 1:.5}, ARMS["reference"])
        self.assertEqual(draws, 8)
        self.assertEqual(dict(zip(idx, weights)), {0:.125, 1:.125, 7:.25, 8:.25, 9:.25})
        self.assertEqual(sample_weights(g, {0:1.}, ARMS["errors"]), ([0, 8, 9], [.5, .25, .25], 3))

    def test_empty_pool_and_frozen_front_end(self):
        torch.manual_seed(9)
        model = BirdClassifier(3, feature_dim=4, descriptor_dim=4, local_queries=1, dg_width=32)
        x = torch.randn(11, 8)
        y = np.array([0]*8+[1]*3)
        before = {k:v.clone() for k,v in model.state_dict().items()}
        self.assertEqual(refine(model, x, y, [], ARMS["all"], 42)["steps"], 0)
        self.assertTrue(all(torch.equal(v, before[k]) for k,v in model.state_dict().items()))
        r = refine(model, x, y, [event(0, 0, 1)], ARMS["all"], 42)
        self.assertEqual((r["steps"], r["parameters"], r["draws"]), (5, 32*12, 20))
        for k,v in model.state_dict().items():
            self.assertEqual(not torch.equal(v, before[k]), k.startswith("dg_projection.") or k=="class_weights")
