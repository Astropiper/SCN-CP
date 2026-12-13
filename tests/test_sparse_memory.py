"""Check the contribution scores and the lifetime of the sparse replay inputs."""

import unittest

import numpy as np
import torch

from scn_cp.attribution import decompose
from scn_cp.model import BirdClassifier
from scn_cp.replay import ReplayBuffer
from scn_cp.sparse_memory import prepare_memory
from scn_cp.train import _fixed_batches


class MemoryCache:
    num_patches = 4

    def __init__(self):
        self.tokens = torch.randn(6, 5, 7).half()
        self.labels = np.array([0, 0, 1, 1, 0, 1])
        self.is_train = np.ones(6, dtype=bool)
        self.reads = []

    def read(self, indices):
        self.reads.extend(indices.tolist())
        return self.tokens[indices].clone()


class SparseMemory(unittest.TestCase):
    def test_bottom_mask_uses_winner_contributions_and_persists_in_replay(self):
        torch.manual_seed(83)
        cache = MemoryCache()
        model = BirdClassifier(2, feature_dim=7, local_queries=3, descriptor_dim=5,
                               dg_width=24, active_fraction=0.25)
        device = torch.device("cpu")
        train = np.array([0, 1])
        memory, stats = prepare_memory(model, cache, train, 1, device, 2, "bottom", 0.5, np.random.default_rng(5))
        self.assertEqual(cache.reads, [0, 1])
        self.assertEqual(stats["scored_examples"], 2)
        self.assertEqual(stats["dropped_patches_per_example"], 2)
        masked = cache.tokens[train].clone()
        for row, tokens in enumerate(masked):
            trace = decompose(model, tokens)
            scores = (trace["patch"] * trace["preactivation"].sigmoid()[:, None]).abs().mean(dim=0)
            selected = 1 + scores.argsort(stable=True)[:2]
            masked[row, selected] = 0
        torch.testing.assert_close(memory.read(train), masked)

        batches = _fixed_batches(cache, train, None, np.random.default_rng(8), 2, memory)
        tokens, _, rows, _ = next(batches)
        torch.testing.assert_close(tokens, masked[rows])
        with self.assertRaises(ValueError):
            memory.read(np.array([4]))  # Held-out official-training row.
        replay = ReplayBuffer((5, 7), 156, seed=13)
        replay.update(cache, train, memory.read)
        before, _ = replay.read(np.arange(2))
        # The buffer may reorder the two samples in the quota selection.
        self.assertCountEqual(before[:, 0, 0].tolist(), masked[:, 0, 0].tolist())
        for item in before:
            original = masked[(masked[:, 0] == item[0]).all(dim=1)][0]
            torch.testing.assert_close(item, original)

        cache.reads.clear()
        new = np.array([2, 3])
        new_memory, _ = prepare_memory(model, cache, new, 2, device, 2, "bottom", 0.5, np.random.default_rng(6))
        replay.update(cache, new, new_memory.read)
        self.assertTrue(set(cache.reads) <= {2, 3})
        after, labels = replay.read(np.arange(2))
        self.assertEqual(labels.tolist(), [0, 1])
        torch.testing.assert_close(after[0], before[0])
        self.assertEqual(replay.used_bytes, 156)
