import unittest

import torch
from torch.nn import functional as F

from scn_cp.boundary import boundary_code
from scn_cp.model import BirdClassifier


class BoundaryTests(unittest.TestCase):
    def test_surrogate(self):
        model = BirdClassifier(5, dg_width=20, active_fraction=.2)
        gen = torch.Generator().manual_seed(101)
        for r in (torch.rand(7, 20, generator=gen), torch.ones(7, 20)):
            r.requires_grad_()
            expected = model.compete(r)
            predicted = model.classify(expected)
            target = torch.arange(7) % 5
            params = (r, model.class_weights)
            normal = torch.autograd.grad(F.cross_entropy(predicted, target), params)
            for mode in ("near", "random"):
                for scale in (0., .25):
                    state = torch.get_rng_state()
                    z, indices = boundary_code(r, 4, mode, gen, scale)
                    self.assertTrue(torch.equal(torch.get_rng_state(), state))
                    self.assertTrue(torch.equal(z, expected))
                    scores = model.classify(z)
                    self.assertTrue(torch.equal(scores, predicted))
                    mask = torch.zeros_like(r).scatter_(1, indices, 1.)
                    self.assertTrue((mask.sum(1) == 4).all())
                    self.assertFalse((mask * z).any())
                    if mode == "near":
                        torch.testing.assert_close(r.gather(1, indices).sort().values,
                                                   r.sort(descending=True).values[:, 4:8].sort().values)
                    grad, head = torch.autograd.grad(F.cross_entropy(scores, target), params)
                    self.assertTrue(torch.equal(head, normal[1]))
                    u = (r.detach() * (z != 0)).requires_grad_()
                    loss = F.cross_entropy(model.classify(F.normalize(u, dim=1)), target)
                    upstream, = torch.autograd.grad(loss, u)
                    self.assertTrue(torch.equal(grad, normal[0] + scale * mask * upstream))

    def test_random_stream(self):
        r = torch.arange(60.).view(3, 20) + 1
        def sample(seed):
            return boundary_code(r, 4, "random", torch.Generator().manual_seed(seed))[1]
        self.assertTrue(torch.equal(sample(4), sample(4)))
        self.assertFalse(torch.equal(sample(4), sample(5)))
