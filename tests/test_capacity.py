"""Guard parameter matching and the direction of paired capacity comparisons."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_capacity import SEEDS, WIDTHS, hidden, params
from run_cls import METRICS, head
from scn_cp.model import BirdClassifier
from summarize_capacity import KINDS, summarize


class Capacity(unittest.TestCase):
    def test_actual_parameter_counts_and_initialization(self):
        for w in WIDTHS:
            with self.subTest(width=w):
                torch.manual_seed(42)
                dense = BirdClassifier(200, dg=False, dg_width=w)
                torch.manual_seed(42)
                dg = BirdClassifier(200, dg=True, dg_width=w)
                self.assertEqual(dg.active_units, round(.1*w))
                self.assertEqual(dense.active_units, w)
                self.assertEqual(sum(p.numel() for p in dense.parameters()), params(w))
                for a, b in zip(dense.parameters(), dg.parameters(), strict=True):
                    self.assertTrue(torch.equal(a, b))
                mlp = head("mlp", 768, 200, hidden(w))
                self.assertLess(abs(sum(p.numel() for p in mlp.parameters()) - params(w)), 969/2)
        self.assertEqual(hidden(2048), 1881)

    def test_paired_differences(self):
        records = {s: {w: {kind: dict.fromkeys(METRICS, .5) for kind in (*KINDS, "linear")}
                       for w in WIDTHS} for s in SEEDS}
        records[42][64]["dg"]["top1"] = .4
        records[73][64]["dg"]["top1"] = .55
        records[42][2048]["dg"]["top1"] = .6
        row = summarize(records)[64]
        effect = row["contrasts"]["dg - dense"]
        self.assertAlmostEqual(effect["mean"]["top1"], -.025)
        self.assertAlmostEqual(effect["by_seed"][73]["top1"], .05)
        self.assertAlmostEqual(row["vs_2048"]["dg"]["by_seed"][42]["top1"], -.2)


if __name__ == "__main__":
    unittest.main()
