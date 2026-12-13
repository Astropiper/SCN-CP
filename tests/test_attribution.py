"""Tiny deterministic checks for the DG and image-space traces."""

from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

from scn_cp.attribution import class_paths, decompose, intervention, without_each_patch
from scn_cp.model import BirdClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from trace_classes import class_effects, to_original
from trace_direct import regions
from trace_patches import occluded_images


class Attribution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = BirdClassifier(4, feature_dim=7, local_queries=3, descriptor_dim=5,
                                    dg_width=24, active_fraction=.25).eval()
        with torch.no_grad():
            self.model.input_norm.weight.uniform_(.6, 1.4)
            self.model.input_norm.bias.normal_()
        self.tokens = torch.randn(10, 7)

    def test_signed_decomposition_and_winners(self):
        m, x = self.model, self.tokens
        result = decompose(m, x)
        ids = result["units"]
        z = m.dg_projection(m.descriptors(x[None]))[0]
        self.assertEqual(result["paths"].shape, (6, 3, 9))
        self.assertEqual(ids.tolist(), z.topk(6).indices.tolist())
        torch.testing.assert_close(result["paths"].sum((1, 2)) + result["bias"] + result["cls"], z[ids])
        torch.testing.assert_close(result["code"], m.encode(x[None])[0, ids])
        perm = torch.randperm(9)
        other = decompose(m, torch.cat((x[:1], x[1:][perm])))
        torch.testing.assert_close(other["patch"], result["patch"][:, perm])

    def test_deletion_recomputes_competition(self):
        m, x = self.model, self.tokens
        ids = decompose(m, x)["units"]
        check = intervention(m, ids, x, without_each_patch(x, batch_size=4))
        for i in range(9):
            removed = torch.cat((x[:i+1], x[i+2:]))[None]
            z = F.softplus(m.dg_projection(m.descriptors(removed)))[0]
            torch.testing.assert_close(check["original"]-check["drop"][:, i], z[ids])
            self.assertTrue(torch.equal(check["retained"][:, i], m.encode(removed)[0, ids] > 0))

    def test_direct_paths_reconstruct_each_class_including_zero_activation_input(self):
        m, x = self.model, self.tokens
        for zero in (False, True):
            if zero:
                with torch.no_grad():
                    m.dg_projection.weight.zero_()
                    m.dg_projection.bias.zero_()
            trace = decompose(m, x)
            for target, logit in enumerate(m(x[None])[0]):
                parts = class_paths(m, trace, target)
                torch.testing.assert_close(parts["patch"], parts["by_unit"].sum(0))
                torch.testing.assert_close(parts["patch"].sum()+parts["cls"]+parts["bias"], logit)

    def test_positive_shares_are_not_renormalized_to_the_selected_patches(self):
        values = torch.tensor([0., -8., 1., 4., 2., 1.])
        boxes = regions(values, (500, 484), 2)
        self.assertEqual([b["patch_id"] for b in boxes], [3, 4])
        self.assertEqual([b["share"] for b in boxes], [.5, .25])
        self.assertEqual(boxes[0]["opacity"], 1.)
        self.assertLess(boxes[1]["opacity"], boxes[0]["opacity"])
        self.assertEqual(regions(values[:2], (500, 484), 10), [])

    def test_logit_decomposition_includes_replacements(self):
        m = self.model
        code = m.encode(self.tokens[None])[0]
        changed = m.encode(torch.randn(8, 10, 7))
        target = m.classify(code).argmax().item()
        result = class_effects(m, code, changed, target)
        torch.testing.assert_close(result["terms"].sum(1), m.classify(code)[target]-m.classify(changed)[:, target])
        self.assertTrue((result["lost"] > 0).any())

    def test_original_coordinates_and_mask_order(self):
        self.assertEqual(to_original((0, 0, 224, 224), 256, 512), [16, 144, 240, 368])
        self.assertEqual(to_original((0, 0, 224, 224), 512, 256), [144, 16, 368, 240])
        box = to_original((98, 42, 112, 56), 500, 484)
        self.assertTrue(box[0] <= 247 < box[2] and box[1] <= 121 < box[3])
        image = torch.ones(3, 224, 224)
        block = next(occluded_images(image, 56))
        self.assertEqual(int((block[55] == 0).sum()), 3*14*14)
        self.assertFalse(block[55, :, 42:56, 98:112].any())
        self.assertTrue((image == 1).all())
