import unittest

import torch
from torch import nn
from repeat_fusion import ARMS, repeated_reference, Repeated, repeat_loss, paired_margin
from predict import modes


class RepeatTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_complex_projection_and_tail(self):
        block = torch.randn(3, 1, 20, dtype=torch.complex64)
        scale = torch.polar(torch.rand(3, 12) + .2, torch.randn(3, 12))
        x = (block * scale[:, :, None]).flatten(1)
        ref, reliability = repeated_reference(x, 20)
        torch.testing.assert_close(ref, x, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(reliability, torch.ones_like(reliability))
        extra = torch.randn(3, 16, dtype=x.dtype) * 8
        y, _ = repeated_reference(torch.cat((x, extra), dim=1), 20)
        torch.testing.assert_close(y[:, :240], ref)
        zeros = torch.zeros(2, 8192, dtype=x.dtype)
        torch.testing.assert_close(repeated_reference(zeros, 1024)[0], zeros)

    def test_both_transition_directions(self):
        clean = torch.tensor([[4., -2.], [0., 5.], [-1., 0.]])
        raw = torch.tensor([[2., 0.], [2., 0.], [1., 0.]])
        keep = torch.tensor([True, True, False])
        self.assertEqual(paired_margin(clean, raw, clean, keep).item(), 0.)
        damaged = torch.tensor([[0., 1.], [2., 0.], [8., 0.]], requires_grad=True)
        loss = paired_margin(damaged, raw, clean, keep)
        loss.backward()
        self.assertLess(damaged.grad[0, 0], 0.)
        self.assertLess(damaged.grad[1, 1], 0.)
        self.assertEqual(damaged.grad[2].abs().sum().item(), 0.)
        self.assertEqual(paired_margin(damaged, raw, clean, ~keep & keep).item(), 0.)

    def test_training_and_packet_isolation(self):
        class Reader(nn.Module):
            def forward(self, x):
                h = x[:, :20].flatten(1)
                return h[:, :10], h
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            y = x + .2 * torch.randn_like(x)
            for arm in ARMS:
                net = Repeated(arm)
                self.assertEqual(modes(arm), ["raw", "restored"])
                optimizer = torch.optim.AdamW(net.optimizer_groups(), lr=.000065)
                with torch.no_grad():
                    torch.testing.assert_close(net(y), net.base(y))
                loss, _ = repeat_loss(net, arm, Reader(), torch.view_as_real, x, y, x,
                                      torch.tensor([1, 0, 1, 0]), "lora")
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
                optimizer.step()
                if net.repeat is not None:
                    with torch.no_grad():
                        self.assertGreater((net(y) - net.base(y)).abs().max().item(), 0.)
                        torch.testing.assert_close(net(y, omit="repeat"), net.base(y))
                        torch.testing.assert_close(net(y)[:1], net(y[:1]), atol=2e-5, rtol=2e-4)
