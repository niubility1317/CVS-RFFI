import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import aperture
import bindings as b
from conditional import Conditional, ConditionalContext, ARMS, LOG_RATIOS
from repeat_fusion import repeat_loss
from predict import modes


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_fitted_source_and_isolation(self):
        with self.assertRaises(ValueError):
            Conditional("B4").prepare_source(b.PARENT / "lora", "wisig", None)
        with patch.dict(b.ROLES, {"wisig": (100, 712), "lora": (100, 712)}), \
                patch.dict(b.N, {"lora": 512}), patch.object(aperture, "FRAMES", 512):
            rng = np.random.default_rng(40)
            for side, n in (("wisig", 256), ("lora", 512)):
                x = (rng.normal(size=(512,n)) + 1j*rng.normal(size=(512,n))).astype("complex64")
                clean = np.pad(x[:, :-24], ((0,0),(24,0))) if side == "wisig" else x
                noise = (rng.normal(size=x.shape) + 1j*rng.normal(size=x.shape))
                noise = (noise*np.geomspace(.03, 2., 512)[:,None]).astype("complex64")
                bank = np.stack([x, clean+noise, clean, clean-noise, clean], axis=1)
                a3 = aperture.fit_operator(bank, side)
                contexts = []
                for arm in ARMS:
                    net = Conditional(arm)
                    net.prepare_source(b.PARENT / side, side, bank)
                    stored = Conditional(arm)
                    stored.load_state_dict(net.state_dict(), strict=True)
                    contexts.append(stored.context)
                self.assertIsNone(contexts[0].operator)
                torch.testing.assert_close(contexts[1].operator, a3)
                torch.testing.assert_close(contexts[2].operator, contexts[3].operator)
                self.assertTrue(torch.all(contexts[3].knots[1:,0] > contexts[3].knots[:-1,0]))
                self.assertTrue(torch.isfinite(contexts[3].operators).all())

    def test_interpolation_and_single_packet(self):
        c = ConditionalContext()
        c.operator.copy_(torch.eye(256) * .5)
        c.knots[:, 0] = torch.linspace(-3., 1., len(c.knots))
        c.knots[:, 1] = -1.25
        for i, r in enumerate(LOG_RATIOS):
            c.operators[i] = torch.eye(256) * r
        y = torch.randn(4, 8192, dtype=torch.complex64)
        torch.testing.assert_close(c.estimate(y), -1.25*y)
        torch.testing.assert_close(c.estimate(y[:1]), c.estimate(y)[:1])
        self.assertTrue(torch.isfinite(c.estimate(torch.zeros_like(y))).all())

    def test_joint_gradient_and_branch_removal(self):
        class Reader(nn.Module):
            def forward(self, v):
                h = v[:, :16].flatten(1)
                return h[:, :10], h
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            y = x + .2 * torch.randn_like(x)
            for a in ARMS:
                torch.manual_seed(aperture.SEED)
                net = Conditional(a)
                self.assertEqual(modes(a), ["raw", "restored"])
                if net.context.operator is not None:
                    net.context.operator.copy_(.75 * torch.eye(256))
                if a == "B4":
                    net.context.knots[:, 0] = torch.linspace(-3., 1., 32)
                    net.context.knots[:, 1] = torch.linspace(-3., 1., 32)
                    for i in range(5):
                        net.context.operators[i].copy_((.9-.1*i) * torch.eye(256))
                opt = torch.optim.AdamW(net.optimizer_groups(), lr=.000065)
                with torch.no_grad():
                    torch.testing.assert_close(net(y), net(y, omit="context"))
                loss, _ = repeat_loss(net, a, Reader(), torch.view_as_real, x, y, x,
                                      torch.tensor([1, 0, 1, 0]), "lora")
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                opt.step()
                with torch.no_grad():
                    self.assertGreater((net(y)-net(y, omit="context")).abs().max().item(), 0.)
                    torch.testing.assert_close(net(y)[:1], net(y[:1]), atol=2e-5, rtol=2e-4)
