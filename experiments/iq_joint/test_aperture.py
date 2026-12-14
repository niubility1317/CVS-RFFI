import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

import aperture
import bindings as b
from aperture import Aperture, ARMS, fit_operator
from repeat_fusion import repeat_loss
from predict import modes


class ApertureTests(unittest.TestCase):
    def test_reject_other_domain_and_wrong_length(self):
        net = Aperture("A3")
        with self.assertRaises(ValueError):
            net.prepare_source(b.PARENT / "wisig", "lora", None)
        with self.assertRaises(ValueError):
            fit_operator(np.empty((1, 5, 256)), "lora")

    def test_fit_then_freeze_observation_map(self):
        rng = np.random.default_rng(9)
        with patch.dict(b.ROLES, {"wisig": (200, 612), "lora": (200, 612)}), \
                patch.dict(b.N, {"lora": 512}), patch.object(aperture, "FRAMES", 512):
            for side, n in (("wisig", 256), ("lora", 512)):
                x = (rng.normal(size=(512, n)) + 1j*rng.normal(size=(512, n))).astype("complex64")
                x[:, -24:] = x[:, :24]
                y = np.pad(x[:, :-24], ((0, 0), (24, 0))) if side == "wisig" else 2*x
                data = np.stack((x, y, x, y, x), 1)
                model = Aperture("A4")
                model.prepare_source(b.PARENT / side, side, data)
                loaded = Aperture("A4")
                loaded.load_state_dict(model.state_dict(), strict=True)
                w = loaded.context.operator
                self.assertFalse(w.requires_grad)
                self.assertEqual(w.shape, (256, 256))
                raw = torch.tensor(y[:, :256])
                if side == "wisig":
                    raw = torch.nn.functional.pad(raw[:, 24:], (0, 24))
                est = raw @ w
                self.assertLess((est - torch.tensor(x[:, :256])).abs().mean().item(), .03)

    def test_both_native_lengths_and_joint_gradient(self):
        torch.set_num_threads(2)
        class Reader(nn.Module):
            def forward(self, v):
                h = v[:, :16].flatten(1)
                return h[:, :10], h
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            y = x + .2 * torch.randn_like(x)
            for a in ARMS:
                self.assertEqual(modes(a), ["raw", "restored"])
                net = Aperture(a)
                if net.context is not None:
                    net.context.operator.copy_(.75 * torch.eye(256, dtype=y.dtype))
                opt = torch.optim.AdamW(net.optimizer_groups(), lr=.000065)
                with torch.no_grad():
                    torch.testing.assert_close(net(y), net.base(y))
                loss, _ = repeat_loss(net, a, Reader(), torch.view_as_real, x, y, x,
                                      torch.tensor([0, 1, 0, 1]), "lora")
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in net.parameters()))
                opt.step()
                with torch.no_grad():
                    z = net(y)
                    torch.testing.assert_close(z[:1], net(y[:1]), atol=2e-5, rtol=2e-4)
                    self.assertGreater((z - net(y, omit="repeat")).abs().max().item(), 0.)
                    if net.context is not None:
                        self.assertGreater((z - net(y, omit="context")).abs().max().item(), 0.)
