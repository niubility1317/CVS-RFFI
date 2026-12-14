from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_direct_inverse as m


class DirectInverseTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(109)

    def test_native_round_trip_and_fir_center(self):
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            z = m.synthesis(*m.analysis(x))
            torch.testing.assert_close(z, x, atol=2.e-6, rtol=1.e-5)
            coeff = torch.zeros(4, n, m.TAPS, dtype=x.dtype)
            coeff[..., m.TAPS//2] = 1.
            torch.testing.assert_close(m.ChannelPath.correction(x, coeff), x)
            torch.testing.assert_close(m.aligned(x, x*2j), x*2j)
            torch.testing.assert_close(m.shifted(x, torch.zeros(4, dtype=torch.long)), x)

    def test_fresh_timer_and_gate(self):
        self.assertIs(m.sync, m.h.weak.sync)
        self.assertTrue(callable(m.r.trace.trace_views))
        timer = m.Acquisition().eval()
        x = torch.randn(3, 8192, dtype=torch.complex64)
        with torch.no_grad():
            for p in timer.net.out[-1].parameters():
                p.zero_()
            timer.net.out[-1].bias[-1] = -5.
            timer.net.out[-1].bias[m.sync.SPAN+3] = 10.
        y, lag, active = timer.apply_to(x)
        self.assertFalse(active.any())
        torch.testing.assert_close(y, x)
        self.assertFalse(lag.any())

    def test_distinct_losses_gradient_and_rotation(self):
        for n in (256, 8192):
            z = torch.randn(3, n, dtype=torch.complex64)
            x = z+.04*torch.randn_like(z)
            y = z+.13*torch.randn_like(z)
            costs = []
            for mode in m.VARIANTS:
                torch.manual_seed(m.SEED)
                net = m.DirectInverse(mode)
                cost = m.loss(net, y, z, x)
                cost.backward()
                for branch in (net.channel, net.noise):
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in branch.parameters()))
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()), 0.)
                costs.append(float(cost.detach()))
                with torch.no_grad():
                    a, b, _ = net(y)
                    rot, nr, _ = net(1j*y)
                    torch.testing.assert_close(1j*a, rot, atol=1e-5, rtol=.001)
                    torch.testing.assert_close(1j*b, nr, atol=1e-5, rtol=.001)
            self.assertGreater(costs[1], costs[0])

    @torch.no_grad()
    def test_counterfactuals_support_and_recalculation(self):
        y = torch.randn(5, 256, dtype=torch.complex64)
        active = torch.tensor([True, True, False, False, True])
        for mode in m.VARIANTS:
            net = m.DirectInverse(mode)
            waves, delta = net.interventions(y, active)
            a, n, taps = net(y)
            self.assertFalse(delta[~active].count_nonzero())
            torch.testing.assert_close(delta[:, 0], delta[:, 3]+delta[:, 2])
            torch.testing.assert_close(delta[active, 1], m.ChannelPath.correction(y, taps)[active])
            for j in (4, 5):
                torch.testing.assert_close(m.r.rms(delta[:, 0]), m.r.rms(delta[:, j]))
            if mode == 'coupled':
                self.assertGreater(float((delta[:, 1]-delta[:, 3]).abs().max()), 0.)
            else:
                torch.testing.assert_close(delta[:, 1], delta[:, 3])
            self.assertEqual(waves.shape, (5, 6, 256))

    def test_recovery_and_scoring_shapes(self):
        x = torch.randn(2, 256, dtype=torch.complex64)
        result = m.recover(x, m.Acquisition(), [m.DirectInverse(k) for k in m.VARIANTS])
        y, lag, active, waves, updates = result
        geo = m.diagnostic(y, lag, updates, x, x)
        self.assertEqual(geo.shape, (2, 3, 9))
        self.assertTrue(torch.isfinite(geo).all())
        hits = torch.zeros(6,450,3,6,dtype=torch.bool)
        hits[0,:9,:,0] = True
        hits[0,:5,:,1] = True
        hits[0,:4,:,2] = True
        hits[0,:3,:,3] = True
        record = m.compare(torch.zeros(6,450,5,dtype=torch.bool), hits, torch.zeros(6,450,3,9),
                           torch.ones(6,450,dtype=torch.bool),torch.zeros(6,450))
        self.assertEqual(record['methods']['coupled']['natural'][1]['delta'],6)
        self.assertEqual(record['methods']['coupled']['recompute'][1]['delta'],4)
        self.assertEqual(record['methods']['coupled']['recompute'][0]['delta'],5)
