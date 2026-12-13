"""Regression tests for individual-error refinement and the shared binary readout."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scn_cp.model import BirdClassifier
from scn_cp.pairwise import (ErrorHistory, PairHeads, VARIANTS, candidates, current_groups,
                             match, objectives, optimize, refine, settings)
from scn_cp.replay import ReplayBuffer
from test_correction import TinyCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from summarize_pairs import split_pairs
from summarize_correction import on_pairs


class ErrorPairs(unittest.TestCase):
    def test_only_current_errors_above_cutoff_and_matched_random_sizes(self):
        codes = np.array([[1., 0.], [1., 0.], [.5, .75**.5], [.8, .6], [.8, .6], [0., 1.]])
        y = np.array([0, 0, 1, 1, 1, 1])
        # The second error predicts an unavailable class and the last has no close A.
        scores = np.eye(3)[[1, 2, 1, 1, 1, 0]]
        near, random = current_groups(codes, y, scores, .5, 3, np.random.default_rng(3))
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0][:2], (0, 1))
        self.assertEqual(near[0][2].tolist(), [3, 4])
        self.assertEqual(random[0][:2], (0, 1))
        self.assertEqual(len(set(random[0][2])), 2)
        self.assertTrue((y[random[0][2]] == 1).all())
        self.assertEqual(current_groups(codes, y, scores, 1., 2, np.random.default_rng(3)), ([], []))

    def test_temporary_readouts_share_only_reversed_pairs(self):
        model = BirdClassifier(4, dg_width=12)
        classes = torch.tensor([[2, 0], [0, 2], [2, 1]])
        heads = PairHeads(model, classes)
        self.assertEqual(heads.weights.shape, (2, 2, 12))
        codes = torch.randn(3, 4, 12)
        logits = heads(codes, torch.arange(3))
        torch.testing.assert_close(logits, model.classify(codes).gather(2, classes[:, None].expand(-1, 4, -1)))
        logits[0, 0, 0].backward()
        self.assertIsNone(model.class_weights.grad)
        self.assertEqual((heads.weights.grad.norm(dim=-1) > 0).sum(), 1)
        self.assertEqual(heads.rows[0, 0], heads.rows[1, 1])
        self.assertNotEqual(heads.rows[0, 0], heads.rows[2, 0])

    def test_auxiliary_updates_only_projection_and_disposes_of_heads(self):
        torch.manual_seed(8)
        model = BirdClassifier(4, feature_dim=8, local_queries=2, descriptor_dim=4, dg_width=24)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        x = torch.randn(4, 12)
        events = [(0, 1, np.array([1, 2]), 0., None), (1, 0, np.array([0]), 0., None)]
        cfg = dict(settings("D"), scope="auxiliary", anchors=2, rounds=2)
        info = optimize(model, x, np.array([0, 1, 1, 3]), 4, events, cfg, np.random.default_rng(42))
        self.assertEqual(info["parameters"], (12+1+2)*24)
        self.assertEqual(info["exposures"], [2, 2])
        self.assertEqual(info["steps"], 2)
        self.assertIsNone(info["ce_loss"])
        for k, v in model.state_dict().items():
            self.assertEqual(not torch.equal(before[k], v), k.startswith("dg_projection."))

    def test_old_new_directions_follow_columns_and_conserve_overall_error(self):
        y = np.repeat(np.arange(3), 2)
        columns = np.array([2, 0, 1])
        pairs = [(0, 1), (1, 2)]
        scores = np.array([[2., 0., 2.], [0., 0., 1.], [0., 0., 1.], [2., 0., 0.],
                           [0., 1., 0.], [0., 1., 0.]])
        rows = list(on_pairs(scores, columns, y, pairs).values())
        groups = split_pairs(scores, y, pairs, columns, 2, rows)
        self.assertEqual(groups["old_new"]["old_to_new"], .5)
        self.assertEqual(groups["old_new"]["new_to_old"], .5)
        self.assertEqual(groups["old_old"]["binary_error"], 0.)
        self.assertEqual(sum(g["contribution"] for g in groups.values()), .25)

    def test_current_and_historical_mistakes_without_unavailable_classes(self):
        history = ErrorHistory()
        ids = np.array([5, 8, -1, -2])
        y = np.array([0, 0, 1, 2])
        history.observe(ids, torch.tensor([[0, 2, 0, 0], [0, 0, 0, 4], [2, 1, 0, 0], [0, 0, 2, 0]]),
                        torch.tensor(y))
        history.observe(ids[:1], torch.tensor([[0, 0, 2, 0]]), torch.tensor(y[:1]))
        scores = np.array([[4, 1, 3, 0], [1, 0, 0, 2], [0, 3, 0, 0], [0, 3, 1, 0]])
        self.assertEqual(history.count, 4)
        self.assertEqual(candidates(history, ids, y, scores, 3), [(-2., 3, 1), (1., 0, 2), (3., 2, 0)])
        self.assertEqual(candidates(history, ids, y, scores, 1), [(-2., 3, 1)])

    def test_neighbors_use_only_rival_species_and_code_cosine(self):
        code = np.array([[1., 0.], [1., 0.], [0., 1.], [.8, .6], [.6, .8], [-1., 0.]])
        labels = np.array([0, 2, 1, 1, 1, 1])
        for key, expected in (("E", [3, 4, 2]), ("C", [3])):
            event = match(code, labels, [(-1., 0, 1)], VARIANTS[key], np.random.default_rng(2))[0]
            self.assertEqual(event[2].tolist(), expected)
        random = match(code, labels, [(-1., 0, 1)], VARIANTS["B"], np.random.default_rng(2))[0]
        self.assertEqual(len(set(random[2])), 3)
        self.assertTrue((labels[random[2]] == 1).all())

    def test_balanced_losses_mask_padding_and_exclude_third_class(self):
        scores = torch.tensor([[[2., 9., 1.], [1., 3., 2.], [3., 5., 2.], [9., 1., 6.]]],
                              requires_grad=True)
        binary, ce = objectives(scores, torch.tensor([2]), torch.tensor([0]),
                                torch.tensor([[True, True, False]]))
        y = torch.tensor([2, 0, 0])
        weights = torch.tensor([.5, .25, .25])
        expected = F.cross_entropy(scores[0, :3], y, reduction="none") @ weights
        ref = F.cross_entropy(scores[0, :3][:, [2, 0]], torch.tensor([0, 1, 1]), reduction="none") @ weights
        torch.testing.assert_close(binary, ref)
        torch.testing.assert_close(ce, expected)
        binary.backward()
        self.assertEqual(scores.grad[0, :, 1].abs().sum(), 0)
        self.assertEqual(scores.grad[0, 3].abs().sum(), 0)
        self.assertLess(scores.grad[0, 0, 2], 0)
        self.assertGreater(scores.grad[0, 1, 2], 0)

    def test_all_variants_update_only_intended_parameters(self):
        torch.manual_seed(23)
        x = torch.randn(4, 12)
        y = np.array([0, 1, 1, 1])
        for key, variant in VARIANTS.items():
            model = BirdClassifier(4, feature_dim=8, local_queries=2, descriptor_dim=4, dg_width=24,
                                   active_fraction=.4)
            before = {n: p.clone() for n, p in model.named_parameters()}
            events = [(0, 1, np.arange(1, 1+variant.k), 0., None)]
            cfg = dict(settings(key), anchors=2, batch_events=2, rounds=1)
            info = optimize(model, x, y, 3, events, cfg, np.random.default_rng(42))
            self.assertEqual(info["exposures"], [2])
            for name, p in model.named_parameters():
                should_move = ((name == "class_weights" and variant.scope != "projection") or
                               (name.startswith("dg_projection.") and variant.scope != "head"))
                self.assertEqual(not torch.equal(p, before[name]), should_move, (key, name))
            self.assertTrue(torch.equal(model.class_weights[3], before["class_weights"][3]))
            if variant.ce == 0:
                self.assertTrue(torch.equal(model.class_weights[2], before["class_weights"][2]))

    def test_only_current_rows_and_budgeted_replay_are_read(self):
        torch.manual_seed(7)
        cache = TinyCache()
        model = BirdClassifier(4, feature_dim=8, local_queries=2, descriptor_dim=4, dg_width=20)
        memory = ReplayBuffer((5, 8), 2*(5*8*2+8), 7)
        memory.update(cache, np.flatnonzero(cache.is_train & (cache.labels < 2)))
        cache.reads.clear()
        current = np.flatnonzero(cache.is_train & (cache.labels >= 2))
        protocol = SimpleNamespace(class_order=np.array([1, 0, 3, 2]), class_to_column=np.array([1, 0, 3, 2]))
        history = ErrorHistory()
        history.mistakes = {(int(current[0]), 1), (-1, 2)}
        cfg = dict(settings("E"), variant="E", anchors=16, rounds=1)
        r = refine(model, cache, current, memory, protocol, 4, torch.device("cpu"), cfg, history, 42, 2)
        self.assertEqual(set(cache.reads), set(current))
        self.assertEqual(r["pool_size"], len(current)+2)
        self.assertGreater(r["replay_draws"], 0)
        self.assertEqual(r["steps"], 2)
        self.assertEqual(sum(e["exposures"] for e in r["events"]), 16)
        for e in r["events"]:
            labels = [cache.labels[i] if i >= 0 else memory.labels[-1-i] for i in e["rows"]]
            self.assertEqual(labels, [e["a"]] + [e["b"]] * (len(labels)-1))


if __name__ == "__main__":
    unittest.main()
