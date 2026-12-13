"""In-memory regression tests. No images, downloads, or GPU required."""
import unittest

import numpy as np
import torch

from scn_cp.correction import CorrectionStage
from scn_cp.metrics import evaluate_separation
from scn_cp.model import BirdClassifier
from scn_cp.replay import ReplayBuffer


class TinyCache:
    def __init__(self):
        self.class_names = ("A", "B", "C", "D")
        self.feature_dim = 8
        self.labels = np.repeat(np.arange(4), 8)
        self.is_train = np.arange(32) % 8 < 5
        self.tokens = torch.randn(32, 5, 8).half()
        self.tokens[:, 0, 0] = torch.arange(32)
        self.reads = []

    def read(self, indices):
        self.reads.extend(indices)
        return self.tokens[indices]


class Corrections(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cache = TinyCache()
        self.model = BirdClassifier(4, feature_dim=8, local_queries=2, descriptor_dim=4,
                                    dg_width=20, active_fraction=0.25)
        self.order = np.array([1, 0, 3, 2])
        self.replay = ReplayBuffer((5, 8), 10 * (5 * 8 * 2 + 8), seed=7)
        self.replay.update(self.cache, np.flatnonzero(self.cache.is_train & (self.cache.labels < 2)))
        self.new = np.flatnonzero(self.cache.is_train & (self.cache.labels >= 2))
        self.cache.reads.clear()

    def stage(self, scope="projection", replay=True, n=4):
        return CorrectionStage(self.model, self.cache, self.new, self.replay if replay else None,
                               self.order, 4, np.random.default_rng(12), scope, .001, .01, n)

    def test_old_anchor_new_rival_projection_only(self):
        stage = self.stage()
        before = {k: v.clone() for k, v in self.model.named_parameters()}
        inputs = []
        hook = self.model.descriptor_projection.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0][:, 0, 0].int().tolist()))
        # Class 0 replay anchor predicted as class 3 (column 2).
        stage.step(7, torch.tensor([[0., 0., 1., 0.]]), torch.tensor([0]), np.array([-1]))
        hook.remove()
        self.assertEqual(stage.events, [[7, 0, 3]])
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(len(set(inputs[0])), 8)
        self.assertEqual(inputs[0][0], int(self.replay.read(np.array([0]))[0][0, 0, 0]))
        self.assertTrue(set(inputs[0][:4]).issubset(range(5)))
        self.assertTrue(set(inputs[0][4:]).issubset(range(24, 29)))
        self.assertTrue(set(self.cache.reads).issubset(self.new))
        self.assertEqual(stage.summary()["replay_draws"], 4)
        for name, param in self.model.named_parameters():
            self.assertEqual(not torch.equal(before[name], param), name.startswith("dg_projection."))
        self.assertTrue(0 <= stage.summary()["anchor_support_replaced"] <= 1)

    def test_missing_class_or_short_quota_never_falls_back_to_cache(self):
        for stage in (self.stage(replay=False), self.stage(n=6)):
            stage.step(0, torch.tensor([[0., 1., 0., 0.]]), torch.tensor([2]), self.new[:1])
            self.assertEqual(stage.events, [])
            self.assertEqual(stage.summary()["skipped_unavailable"], 1)
            self.assertEqual(self.cache.reads, [])

    def test_good_predictions_skip_and_random_control_matches_time_and_source(self):
        stage = self.stage("all")
        correct = torch.tensor([[0., 0., 0., 1.]])
        stage.step(1, correct, torch.tensor([2]), self.new[:1])
        self.assertEqual(stage.events, [])
        self.assertEqual(stage.summary()["batches_with_errors"], 0)
        before = self.model.class_weights.clone()
        stage.start_epoch([[3, 2, 0], [6, 0, 1]])
        for i in range(7):
            stage.step(i, correct, torch.tensor([2]), self.new[:1])
        self.assertFalse(torch.equal(before, self.model.class_weights))
        self.assertEqual([e[0] for e in stage.events], [3, 6])
        self.assertEqual([(a < 2, b < 2) for _, a, b in stage.events], [(False, True), (True, True)])
        self.assertTrue(all(a != b for _, a, b in stage.events))
        self.assertEqual(stage.summary()["replay_draws"], 12)

    def test_support_and_auc_against_explicit_pairs(self):
        val = np.arange(5, 32, 8)
        test = np.flatnonzero(np.arange(32) % 8 >= 6)
        columns = np.argsort(self.order)
        r = evaluate_separation(self.model, self.cache, val, test, columns, torch.device("cpu"), 3, 6)
        with torch.no_grad():
            codes = self.model.encode(self.cache.read(test))
            scores = self.model.classify(codes).numpy()[:, columns]
        mask = (codes.numpy() > 0).astype(float)
        overlap = mask @ mask.T / self.model.active_units
        self.assertAlmostEqual(r["within_support_overlap"], np.mean([overlap[i,i+1] for i in range(0,8,2)]))
        for item in r["pairs"]:
            a,b = item["class_ids"]
            self.assertAlmostEqual(item["between_support_overlap"], overlap[2*a:2*a+2, 2*b:2*b+2].mean())
            d = scores[:,a] - scores[:,b]
            auc = np.mean([float(x > y) + 0.5 * (x == y) for x in d[2*a:2*a+2] for y in d[2*b:2*b+2]])
            self.assertAlmostEqual(item["pairwise_auc"], auc)


if __name__ == "__main__":
    unittest.main()
