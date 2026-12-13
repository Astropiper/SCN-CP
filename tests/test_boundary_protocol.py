"""Check the validation split and development thresholds without cached images."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from evaluate_boundary import folds
from summarize_boundary import check_gate


class BoundaryProtocol(unittest.TestCase):
    def test_gate_requires_all_conditions(self):
        base = dict(top1=-.003, old=-.005, new=-.01, forgetting=.005, binary_error=0.)
        fresh = dict(binary_error=-.01, auc=.005)
        self.assertTrue(all(check_gate(dict(original=base, fresh=fresh)).values()))
        for key in base:
            row = dict(base)
            row[key] += .00001 if key in ("forgetting", "binary_error") else -.00001
            self.assertFalse(all(check_gate(dict(original=row, fresh=fresh)).values()))
        for key, shift in (("binary_error",.00001),("auc",-.00001)):
            row = dict(fresh)
            row[key] += shift
            self.assertFalse(all(check_gate(dict(original=base, fresh=row)).values()))

    @patch("evaluate_boundary._hard_pairs",return_value=(np.arange(25),np.arange(1,26),None))
    def test_fold_exclusion_and_stability(self, _):
        cache = SimpleNamespace(labels=np.arange(1200)%200,image_ids=np.arange(1200)[::-1])
        p = SimpleNamespace(validation_indices=np.arange(1200),class_order=np.arange(200))
        plan = folds(cache,p,42)
        self.assertEqual(plan,folds(cache,p,42))
        self.assertEqual(plan[0]["selection"],plan[1]["scored"])
        self.assertEqual(plan[1]["selection"],plan[0]["scored"])
        for f in plan:
            self.assertFalse(set(f["scored"]) & set(f["selection"]))
            np.testing.assert_array_equal(np.bincount(cache.labels[f["scored"]]),np.full(200,3))
