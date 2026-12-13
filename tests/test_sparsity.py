import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_sparsity import RATES, SEEDS, WIDTH, active
from summarize_sparsity import BirdClassifier, METRICS, aggregate


class Sparsity(unittest.TestCase):
    def test_support_and_dense_equivalence(self):
        self.assertEqual([active(r) for r in RATES], [102, 205, 410, 819, 1229, 2048])
        values = torch.arange(1, WIDTH+1, dtype=torch.float32).view(1, -1)
        for r in RATES:
            model = BirdClassifier(200, active_fraction=r/100)
            z = model.compete(values)
            self.assertEqual(int(z.count_nonzero()), active(r))
            if r == 100:
                torch.testing.assert_close(z, BirdClassifier(200, dg=False).compete(values))

    def test_ties_and_reference_direction(self):
        rows = {s: {r: dict.fromkeys(METRICS, .5) for r in RATES} for s in SEEDS}
        rows[42][5]["binary"] = .4
        rows[73][10]["binary"] = .4
        rows[42][20]["top1"] = .6
        result = aggregate(rows)
        self.assertEqual(result["best_k"]["binary"], [102, 205])
        self.assertEqual(result["best_k"]["top1"], [410])
        self.assertAlmostEqual(result["differences_from_percent"][100][5]["mean"]["binary"], -.05)
