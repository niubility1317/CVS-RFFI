import unittest
import torch
from torch import nn

import bindings as b
from dual import ARMS, Dual, remove_overlap
from repeat_fusion import repeat_loss
from predict import modes


class DualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_regularized_projection(self):
        ref = torch.randn(4, 8192, dtype=torch.complex64)
        raw = (.25 + .5j) * ref
        innovation = remove_overlap(raw, ref)
        self.assertLess(innovation.abs().mean(), .001 * raw.abs().mean())
        torch.testing.assert_close(remove_overlap(raw, torch.zeros_like(raw)), raw)
        torch.testing.assert_close(innovation[:1], remove_overlap(raw[:1], ref[:1]))

    def test_reject_cross_domain(self):
        with self.assertRaises(ValueError):
            Dual("C1").prepare_source(b.PARENT / "lora", "wisig", None)
        with self.assertRaises(ValueError):
            Dual("A3")

    def test_same_capacity_filters_and_withdrawal(self):
        class Reader(nn.Module):
            def forward(self, v):
                h = v[:, :16].flatten(1)
                return h[:, :10], h
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            y = x + .2 * torch.randn_like(x)
            sizes = set()
            for arm in ARMS:
                self.assertEqual(modes(arm), ["raw", "restored"])
                torch.manual_seed(97)
                net = Dual(arm)
                sizes.add(sum(p.numel() for p in net.parameters()))
                net.context.operator.copy_(.85 * torch.eye(256))
                opt = torch.optim.AdamW(net.optimizer_groups(), lr=.000065)
                with torch.no_grad():
                    torch.testing.assert_close(net(y), net.base(y))
                loss, _ = repeat_loss(net, arm, Reader(), torch.view_as_real, x, y, x,
                                      torch.tensor([1, 0, 1, 0]), "lora")
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in net.parameters()))
                for g in net.context.kernel[-1].weight.grad.chunk(2):
                    self.assertGreater(g.abs().sum(), 0.)
                opt.step()
                with torch.no_grad():
                    z = net(y)
                    no_first = net(y, omit="primary")
                    no_second = net(y, omit="secondary")
                    base = net(y, omit="context")
                    torch.testing.assert_close(z + base, no_first + no_second)
                    self.assertGreater((z - no_first).abs().sum(), 0.)
                    self.assertGreater((z - no_second).abs().sum(), 0.)
                    torch.testing.assert_close(z[:1], net(y[:1]), atol=2e-5, rtol=2e-4)
            self.assertEqual(len(sizes), 1)
