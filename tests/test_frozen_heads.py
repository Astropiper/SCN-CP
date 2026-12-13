"""Readout-only updates must preserve both sparse and dense feature maps."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from refit_heads import BirdClassifier, digest, encode, fit, schedule


class FrozenHeads(unittest.TestCase):
    def test_same_order_and_initialization_across_encodings(self):
        seed = 42
        orders = schedule(seed, 35, 2)
        np.testing.assert_array_equal(orders, schedule(seed, 35, 2))
        for order in orders:
            np.testing.assert_array_equal(np.sort(order), np.arange(35))
        initial = []
        for dg in (True, False):
            for fresh in (False, True):
                torch.manual_seed(22 if dg else 33)
                model = BirdClassifier(5, feature_dim=8, descriptor_dim=6, local_queries=2, dg_width=25, dg=dg)
                tokens = torch.randn(35, 5, 8)
                before = {n: w.detach().clone() for n,w in model.named_parameters()}
                x = encode(model, len(tokens), lambda idx: tokens[idx])
                report = fit(model, x, torch.arange(35)%5, orders, seed, fresh)
                self.assertEqual(report["steps"], 4)
                self.assertEqual(report["draws"], 70)
                self.assertEqual(report["parameters"], 125)
                self.assertFalse(x.requires_grad)
                self.assertTrue(torch.equal(x, encode(model,len(tokens),lambda idx: tokens[idx])))
                for name,w in model.named_parameters():
                    self.assertEqual(w.requires_grad, name == "class_weights")
                    self.assertEqual(torch.equal(w, before[name]), name != "class_weights")
                self.assertEqual(report["initial_sha256"] == digest(before["class_weights"].numpy()), not fresh)
                if fresh:
                    initial.append(report["initial_sha256"])
        self.assertEqual(initial[0], initial[1])


if __name__ == "__main__":
    unittest.main()
