import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from scn_cp.completion import Memory, complete
from scn_cp.discrimination import RareActivationStats, population_loss, population_weights, refine, support, weak_pairs
from scn_cp.model import BirdClassifier
from scn_cp.train import add_train_arguments, run_training
from scn_cp.protocol import make_protocol
from test_correction import TinyCache


class TestPopulation(unittest.TestCase):
    def test_online_penalty_uses_live_winners_and_excludes_snapshot_anchor(self):
        stats = RareActivationStats(
            winners=torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.bool),
            totals=torch.tensor([[0., 2., 3., 11., 1.]]),
            counts=torch.tensor([11.]),
        )
        response = torch.tensor([[2., 2., 2., 1., .1]], requires_grad=True)
        embeddings = torch.tensor([[.5, .5, .5, .25, 0.]])
        stats.penalty(response, embeddings, torch.tensor([0]), np.array([0]), 4, .20).backward()
        grad = response.grad[0]
        self.assertGreater(grad[1], 0)
        torch.testing.assert_close(grad[0], 2 * grad[1])
        torch.testing.assert_close(grad[2:], torch.zeros(3))

    @patch("scn_cp.plots.save_training_plots")
    @patch("builtins.print")
    def test_regular_rarity_schedule_reuses_replay_and_keeps_warmup(self, _print, _plot):
        torch.manual_seed(12)
        cache = TinyCache()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({
                "format_version": 1, "class_names": list(cache.class_names),
            }))
            np.save(root / "image_ids.npy", np.arange(len(cache.labels)))
            np.save(root / "labels.npy", cache.labels)
            np.save(root / "is_train.npy", cache.is_train)
            np.save(root / "tokens.npy", cache.tokens.numpy())
            parser = argparse.ArgumentParser()
            add_train_arguments(parser)
            base = ["--cache", str(root), "--device", "cpu", "--base-classes", "2", "--classes-per-stage", "2",
                    "--epochs", "4", "--no-adaptive-sampling", "--no-adaptive-stopping", "--dg-width", "20",
                    "--descriptor-dim", "4", "--batch-size", "4", "--replay-mib", ".001", "--pair-count", "0",
                    "--descriptor-source", "patch-only"]
            results = []
            for arm, extra in (("ce", []), ("rare", ["--rare-activation-start-epoch", "3"])):
                dest = root / arm
                run_training(parser.parse_args(base + ["--output", str(dest)] + extra))
                results.append(json.loads((dest / "metrics.json").read_text())["stages"])
            plain, rare = results
            self.assertEqual(plain[0]["epoch_train_losses"][:2], rare[0]["epoch_train_losses"][:2])
            for ce_stage, rare_stage in zip(plain, rare, strict=True):
                recorded = rare_stage["rare_activation"]
                self.assertEqual(recorded["epochs"], [3, 4])
                self.assertEqual(ce_stage["optimizer_steps"], rare_stage["optimizer_steps"])
                self.assertEqual(recorded["reference_current_draws"], 2 * rare_stage["training_pool_size"])
                self.assertEqual(recorded["reference_replay_draws"], 2 * rare_stage["replay_samples_before_stage"])
            self.assertTrue(any(loss > 0 for s in rare for loss in s["rare_activation"]["epoch_unweighted_losses"]))

    def test_leave_one_out_and_small_group(self):
        win = torch.tensor([[1., 1., 0., 0.]])
        totals = torch.tensor([[1., 3., 3., 3.], [0., 1., 0., 3.]])
        rare, extra = population_weights(win, totals, torch.tensor([5., 5.]),
                                         torch.tensor([0]), torch.tensor([1]))
        self.assertAlmostEqual(rare[0,0].item(), 4/9)
        self.assertEqual(rare[0,1:].sum(), 0)
        self.assertGreater(extra[0,2], 0)
        self.assertEqual(extra[0,[0,1,3]].sum(), 0)

    def test_penalize_rare_and_recruit_below_threshold(self):
        response = torch.tensor([[2., 1.6, 1.4, .4]], requires_grad=True)
        self.assertEqual(support(response, 2).tolist(), [[1.,1.,0.,0.]])
        rare, recruit = population_loss(response, torch.tensor([[0.,1.,0.,0.]]),
                                        torch.tensor([[0.,0.,1.,0.]]), 2)
        (rare+recruit).backward()
        self.assertGreater(response.grad[0,1], 0)
        self.assertLess(response.grad[0,2], 0)
        self.assertEqual(response.grad[0,[0,3]].abs().sum(), 0)
        mask = support(response.detach() - .2 * response.grad, 2)
        self.assertEqual(mask.tolist(), [[1.,0.,1.,0.]])

    def test_risky_pairs_use_available_classes_only(self):
        y = np.array([0,0,1,1,3,3])
        scores = np.array([[2,2,9,0],[2,1,9,0],[2,2,9,0],[1,2,9,0],[0,0,9,5],[0,0,9,5]])
        pairs, _ = weak_pairs(scores,y,4,3)
        self.assertEqual(pairs[0], (0,1))
        self.assertTrue(all(2 not in pair for pair in pairs))

    def test_refinement_never_reads_test_and_freezes_other_layers(self):
        torch.manual_seed(18)
        cache = TinyCache()
        p = make_protocol(cache.labels, cache.is_train, 4, 2, .4, 42)
        parser = argparse.ArgumentParser()
        add_train_arguments(parser)
        args = parser.parse_args(["--cache","unused","--output","unused","--discrimination","group",
                                  "--discrimination-error","0","--discrimination-rounds","2"])
        model = BirdClassifier(4, feature_dim=8, local_queries=2, descriptor_dim=4,
                               dg_width=20, active_fraction=args.active_fraction)
        state = {k:v.clone() for k,v in model.named_parameters()}
        info = refine(model, cache, p, p.train_indices, None, 4, 0, torch.device("cpu"), args, 1)
        self.assertTrue(1 <= len(info["rounds"]) <= 2)
        self.assertTrue(set(cache.reads).isdisjoint(p.test_indices))
        for name, v in model.named_parameters():
            if not name.startswith("dg_projection."):
                self.assertTrue(torch.equal(v, state[name]))
        self.assertEqual(info["available_samples"], [3]*4)

    def test_ca1_abstains_on_tied_memory(self):
        query = torch.tensor([[1., 0., 0.]])
        local = torch.tensor([[[1.,0.]]])
        bank = Memory(torch.tensor([[0.,1.,0.],[0.,0.,1.]]),
                      local.repeat(2,1,1),torch.tensor([0,1]),2)
        outputs = complete(query, local, bank)
        self.assertTrue(torch.equal(outputs["ca3_ca1"], query))
        self.assertLess(F.cosine_similarity(outputs["ca3"], query).item(), .99)
        for z in outputs.values():
            self.assertTrue(torch.allclose(z.norm(dim=-1), torch.ones(1)))


if __name__ == "__main__":
    unittest.main()
