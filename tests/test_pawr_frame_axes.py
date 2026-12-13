from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_frame_axes as m


class FrameAxes(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(31)

    def test_same_initial_heads_and_identical_start_angle(self):
        for length in (256, 8192):
            x = torch.randn(4, 5, length, dtype=torch.complex64)
            z = x[:, 2]
            nets = []
            for mode in m.VARIANTS[1:]:
                torch.manual_seed(m.c.SEED)
                nets.append(m.OrientedPair(mode))
            for net in nets[1:]:
                for a, b in zip(nets[0].paths.parameters(), net.paths.parameters(), strict=True):
                    torch.testing.assert_close(a, b)
            with torch.no_grad():
                torch.testing.assert_close(nets[-1].angle(x, z).rad2deg(), torch.full((4,1,1), 45.))
                torch.testing.assert_close(nets[-1](x,z)[0], nets[1](x,z)[0], atol=1.e-6, rtol=1.e-5)

    def test_controller_gradients_and_no_peer_input(self):
        x = torch.randn(4, 5, 256, dtype=torch.complex64)
        z = x[:, 2]
        net = m.OrientedPair('adaptive')
        y = net(x,z)[0]
        cost = m.c.objective(y, z, torch.randn_like(z)*.03)
        cost.backward()
        self.assertTrue(torch.isfinite(net.controller[-1].weight.grad).all())
        self.assertGreater(float(net.controller[-1].weight.grad.abs().sum()), 0.)
        with torch.no_grad():
            net.controller[-1].weight.normal_(std=.5)
            new = x.clone()
            new[:, 3:] *= 4.j
            torch.testing.assert_close(net.angle(x,z), net.angle(new,z))
            torch.testing.assert_close(net(new,z)[0][:, 0], net(x,z)[0][:, 0])
            self.assertGreater(float(net.angle(x,z).std()), 1.e-5)
            a, b = net(x,z)[0].unbind(1)
            cos = m.c.b.product(a,b)/(m.c.r.rms(a)*m.c.r.rms(b))
            self.assertLess(float(cos.abs().max()), 1.e-4)

    def test_preferred_axis_does_not_change_the_reference(self):
        x = torch.randn(4, 5, 256, dtype=torch.complex64)
        z = x[:, 4]
        self.assertEqual(m.OrientedPair('swapped').directions(x,z), (1., -1j))
        for name in m.VARIANTS[1:]:
            pair = m.OrientedPair(name)
            d,g = pair.directions(x,z)
            self.assertLess(float((torch.as_tensor(d).conj()*g).real.abs().max().detach()), 1.e-6)
            step = pair(x,z)[0].flatten(-2)
            coefficient = (step*z[:,None].conj()).mean(-1)
            self.assertLess(float(coefficient.abs().max().detach()), 1.e-5)
