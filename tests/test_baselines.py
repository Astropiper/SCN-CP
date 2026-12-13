"""Exercise the full four-way protocol on a tiny local feature bank."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from compare_baseline import compare
from run_baselines import configuration, run_suite
from scn_cp.train import run_training
from summarize_baselines import collect
from scn_cp.metrics import _hard_pairs
from scn_cp.model import DESCRIPTOR_SOURCES, BirdClassifier


class Baselines(unittest.TestCase):
    def test_patch_pair_selection_depends_only_on_validation_patches(self):
        tokens = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
        cache = SimpleNamespace(class_names=list("ABC"), labels=np.arange(3), feature_dim=2,
                                read=lambda rows: tokens[rows])
        rows = np.arange(3)
        cls = _hard_pairs(cache, rows, 2, 1)
        patches = _hard_pairs(cache, rows, 2, 1, "patch-mean")
        self.assertEqual((cls[0].item(), cls[1].item()), (0, 1))
        self.assertEqual((patches[0].item(), patches[1].item()), (0, 2))
        tokens[:, 0] = 17
        for before, after in zip(patches, _hard_pairs(cache, rows, 2, 1, "patch-mean"), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_descriptor_ablations_preserve_slots_and_remove_the_intended_input(self):
        torch.manual_seed(42)
        tokens = torch.randn(3, 5, 8)
        models = {source: BirdClassifier(8, feature_dim=8, descriptor_dim=4, dg_width=32,
                                         descriptor_source=source) for source in DESCRIPTOR_SOURCES}
        full = models["full"]
        fused, patches, _ = full.pool_descriptors(tokens)
        for source, model in models.items():
            model.load_state_dict(full.state_dict())
            combined, _, _ = model.pool_descriptors(tokens)
            torch.testing.assert_close(combined[:, 4:], torch.zeros_like(fused[:, 4:])
                                       if source == "cls-only" else fused[:, 4:])
            expected = {"patch-only": torch.zeros_like(fused[:, :4]), "patch-mean": patches.mean(dim=1)}
            torch.testing.assert_close(combined[:, :4], expected.get(source, fused[:, :4]))
            if source != "full":
                altered = tokens.clone()
                removed = slice(1, None) if source == "cls-only" else 0
                altered[:, removed] += 10 * torch.randn_like(altered[:, removed])
                torch.testing.assert_close(model(tokens), model(altered))

    def test_dg_is_parameter_free(self):
        models = []
        for dg in (False, True):
            torch.manual_seed(42)
            model = BirdClassifier(200, dg=dg)
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 1822592)
            models.append(model)
        self.assertEqual([m.active_units for m in models], [2048, 205])
        for a, b in zip(*[m.parameters() for m in models]):
            self.assertTrue(torch.equal(a, b))

    @patch("scn_cp.plots.save_training_plots")
    @patch("builtins.print")
    def test_four_way_report_and_pairing_guards(self, _print, _plot):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({
                "format_version": 1, "class_names": list("ABCDEFGH"),
            }))
            np.save(root / "image_ids.npy", np.arange(64))
            np.save(root / "labels.npy", np.repeat(np.arange(8), 8))
            np.save(root / "is_train.npy", np.arange(64) % 8 < 6)
            np.save(root / "tokens.npy", np.random.default_rng(0).normal(size=(64, 3, 8)).astype("f2"))
            run_suite(root, root, "cpu", [42], small=True)
            report = collect(root, [42])
            (root / "summary.json").write_text(json.dumps(report))
            row = report["runs"][42]
            expected = {"joint-dense", "joint-dg", "replay-dense", "replay-dg"}
            self.assertEqual(set(row), expected)
            self.assertEqual({p.name for p in (root / "seed-42").iterdir()}, expected)
            self.assertEqual(set(report["curves"][42]), {"replay-dense", "replay-dg"})
            self.assertEqual(set(report["mean_effects"]), {
                "dg_in_joint", "dg_in_replay", "replay_vs_joint_dense", "replay_vs_joint_dg",
            })
            for key in ("new", "old", "forgetting", "stage_top1"):
                self.assertIsNone(row["joint-dense"][key])
            self.assertEqual({r["new_draws"] for r in row.values()}, {80})
            self.assertEqual(row["replay-dg"]["replay_draws"], 40)
            self.assertEqual(row["joint-dg"]["replay_draws"], 0)
            self.assertEqual(row["replay-dense"]["steps"], row["replay-dg"]["steps"])
            self.assertIsNone(report["mean_effects"]["replay_vs_joint_dg"]["forgetting"])
            candidate = str(root / "seed-{seed}" / "replay-dg")
            comparison = compare(root, "replay-dense", candidate)
            self.assertEqual(comparison["means"]["delta"], report["mean_effects"]["dg_in_replay"])
            extra = configuration(root, root/"extra", "cpu", 42, 8, "replay", True, True)
            extra.incremental_epochs = 3
            run_training(extra)
            stages = json.loads((root/"extra/metrics.json").read_text())["stages"]
            self.assertEqual([s["epochs_trained"] for s in stages], [2, 3, 3])
            ref = json.loads((root/"seed-42/replay-dg/metrics.json").read_text())
            self.assertEqual(stages[0]["epoch_train_losses"], ref["stages"][0]["epoch_train_losses"])
            path = root / "seed-42/replay-dg/run.json"
            original = json.loads(path.read_text())
            for key, value in (("trainable_parameters", 1), ("split_sha256", {})):
                path.write_text(json.dumps({**original, key: value}))
                with self.assertRaises(ValueError):
                    collect(root, [42])
                with self.assertRaises(ValueError):
                    compare(root, "replay-dense", candidate)


if __name__ == "__main__":
    unittest.main()
