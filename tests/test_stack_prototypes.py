import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from stack_prototypes import combine, prototypes
from summarize_stacked import aggregate
from verify_stacked import transitions


class PrototypeTests(unittest.TestCase):
    def test_columns_and_unit_normalization(self):
        x = torch.tensor([[0.,5.], [1.,0.], [2.,0.]])
        centers, count = prototypes(x, torch.tensor([2,0,2]),3)
        self.assertEqual(count.tolist(), [1,0,2])
        expected = normalize(torch.tensor([[1.,0.], [0.,0.], [1.,1.]]))
        torch.testing.assert_close(centers, expected)

    def test_weight_scale_missing_and_opposite(self):
        w = torch.tensor([[0.,10.], [0.,2.], [-4.,0.]])
        c = torch.tensor([[1.,0.], [0.,0.], [1.,0.]])
        n = torch.tensor([5,0,5])
        fused = combine(w,c,n)
        torch.testing.assert_close(fused[0], normalize(torch.ones(1,2))[0])
        self.assertTrue(torch.equal(w[1:],fused[1:]))
        self.assertTrue(torch.equal(combine(w,c,n,True)[0],c[0]))


class PairedChecks(unittest.TestCase):
    def test_exclude_missing_noise_branches_from_four_seed_mean(self):
        records = {}
        for seed in (42, 73, 401, 509):
            values = {"head20":{"top1":.8}}
            if seed in (42,73):
                values["noise_head20"] = {"top1":.9}
            records[seed] = {k:{"test":values, "validation":values} for k in ("scores","deltas")}
        old = aggregate(records,[42,73])
        self.assertIn("noise_head20",old["test"]["scores"])
        for order in (list(records),list(reversed(records))):
            self.assertEqual(aggregate(records,order)["test"]["scores"],{"head20":{"top1":.8}})

    def test_old_and_new_transitions(self):
        change = transitions(np.array([0,1,2,3]), np.array([0,1,1,1]), np.array([0,3,2,0]), 2)
        self.assertEqual(change["old"]["net"], -1)
        self.assertEqual(change["new"]["net"], 1)
        self.assertEqual(change["old"]["predicted_new_after"], 1)
        self.assertEqual(change["new"]["changed"], 2)
