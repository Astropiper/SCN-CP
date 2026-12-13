import unittest

import torch
from torch.nn import functional as F

from scn_cp.model import BirdClassifier
from scn_cp.spikes import fire, read_counts, simulate


class TestSpikes(unittest.TestCase):
    def test_binary_forward_and_surrogate_backward(self):
        x = torch.tensor([-.2, 0., .2], requires_grad=True)
        output = fire(x)
        self.assertEqual(output.tolist(), [0., 1., 1.])
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([.25, 1., .25]))

    def test_later_winner_and_count_tie(self):
        x = torch.tensor([[3.3, 3., .01]], requires_grad=True)
        events = simulate(x, 2, cap=1)
        self.assertEqual(events.tolist(), [[[1., 0., 0.]], [[0., 1., 0.]]])
        self.assertEqual(read_counts(events, x, 1).tolist(), [[1., 0., 0.]])
        read_counts(events, x, 3)[0, 1].backward()
        self.assertGreater(x.grad[0, 1].item(), 0.)

    def test_zero_spikes_do_not_create_fictitious_winners(self):
        x = torch.full((2, 4), .01, requires_grad=True)
        code = read_counts(simulate(x, 8), x, 2)
        self.assertEqual(code.count_nonzero(), 0)
        code.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_reset_between_images_and_readout_budget(self):
        x = torch.tensor([[1., 1.3, .4, 4.1], [1.4, 1., 1.9, 2.]])
        for mode in ("readout", "step", "both"):
            model = BirdClassifier(3, feature_dim=4, descriptor_dim=2, local_queries=1,
                                   dg_width=4, active_fraction=.5, spike_steps=8,
                                   spike_competition=mode)
            z = model.compete(x)
            torch.testing.assert_close(z, torch.cat([model.compete(row[None]) for row in x]))
            torch.testing.assert_close(z.norm(dim=1), torch.ones(2))
            if mode != "step":
                self.assertTrue(((z > 0).sum(1) == 2).all())
            if mode != "readout":
                self.assertTrue((simulate(x, 8, model.step_cap).sum(-1) <= 2).all())

    def test_analog_path_unchanged_and_checkpoint_compatible(self):
        for dg in (True, False):
            model = BirdClassifier(3, feature_dim=4, descriptor_dim=2, local_queries=1,
                                   dg_width=4, active_fraction=.5, dg=dg)
            x = torch.tensor([[1., 1.3, .4, 4.1]])
            expected = torch.tensor([[0., 1.3, 0., 4.1]]) if dg else x
            torch.testing.assert_close(model.compete(x), F.normalize(expected))
            spiking = BirdClassifier(3, feature_dim=4, descriptor_dim=2, local_queries=1,
                                     dg_width=4, active_fraction=.5, dg=dg, spike_steps=8)
            spiking.load_state_dict(model.state_dict(), strict=True)
