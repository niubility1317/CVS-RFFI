from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_carrier_frames as m


class CarrierFrames(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(89)

    def test_track_constant_and_linearly_varying_carriers(self):
        for n in (32, 128):
            t = torch.arange(n)-(n-1)*.5
            for drift in (0., .0008):
                z = torch.exp(1j*(.29*t+.5*drift*t.square()))[None, None]
                tracked = z*m.carrier(z)
                self.assertGreater(float(tracked.mean().abs()), .999)
                torch.testing.assert_close(m.carrier(z).abs(), torch.ones_like(z.real))

    def test_remote_excludes_neighbors_and_discordant_rotations(self):
        x = torch.randn(3, 8, 32, dtype=torch.complex64)
        x[:, 1] = x[:, 0]
        x[:, 3] = 1j*x[:, 0]
        x[:, 5] = x[:, 0]
        x[:, 5, ::2] *= -1.
        weights = m.remote_weights(x)
        self.assertFalse(weights[:, 0, [0, 1, 5]].any())
        self.assertGreater(float(weights[:, 0, 3].amin()), .95)
        self.assertLessEqual(float(weights.sum(-1).amax()), 1.0001)

    @torch.no_grad()
    def test_isolation_orthogonality_and_rotation(self):
        for n in (256, 8192):
            x = torch.randn(3, 5, n, dtype=torch.complex64)
            ref = x[:, 2]
            model = m.SpectralPair("remote")
            a, _ = model(x, ref)
            changed = x.clone()
            changed[:, 3:] *= -1j
            torch.testing.assert_close(a[:, 0], model(changed, ref)[0][:, 0])
            torch.testing.assert_close(1j*a, model(1j*x, 1j*ref)[0], atol=1.e-6, rtol=.0001)
            dot = m.b.product(a[:, 0], a[:, 1])
            self.assertLess(float((dot/(m.r.rms(a[:, 0])*m.r.rms(a[:, 1]))).abs().max()), 1.e-4)
            self.assertLess(float((ref[:, None].conj()*a.flatten(-2)).mean(-1).abs().max()), 1.e-6)

    def test_backprop_all_paths_and_both_refs(self):
        states = torch.randn(6, 2, 5, 256, dtype=torch.complex64)
        terms = torch.randn(6, 2, 2, 3, 256, dtype=torch.complex64)*.04
        x, ref, parts = m.p.sample((states, terms), torch.Generator().manual_seed(17), 4, "cpu")
        err = m.p.projector(parts, ref).sum(-2).flatten(0, 2)
        for mode in m.VARIANTS[1:]:
            net = m.SpectralPair(mode)
            z, _ = net(x.flatten(0, 2), ref.flatten(0, 2))
            m.objective(z, ref.flatten(0, 2), err).backward()
            for head in net.paths:
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))
                self.assertGreater(float(head.read[-1].weight.grad.abs().sum()), 0.)

    @torch.no_grad()
    def test_nested_control_action_order_and_dose(self):
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*state[:, :2]
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[1] = False
            menu[1, :, 2] = pair[1]
            data = dict(t=state, pair=pair, menu=menu, allow=allow)
            nets = (m.v.c.r.Recovery().eval(), m.v.c.r.Recovery().eval())
            fields, x, _ = m.v.arm_data(data, 0, nets)
            other = state.clone()
            other[:, 3:] *= -2.j
            a, b, _ = m.v.arm_data(dict(data,t=other), 0, nets)
            torch.testing.assert_close(a[:, 0], fields[:, 0])
            torch.testing.assert_close(b[:, 0], x[:, 0])
            width = x.shape[-1]
            def members():
                return [(torch.zeros(width), torch.ones(width), torch.randn(width, 6), torch.zeros(6)) for _ in range(4)]
            params = [[members() for i in range(4)] for role in range(2)]
            params = [m.v.c.deploy([bank], 'cpu')[0] for bank in params]
            choice = torch.tensor([0, 1, 1, 0])
            versions = [m.SpectralPair(k) for k in m.VARIANTS[1:]]
            waves, error, att, energy = m.predict(data, choice, ((nets, params), versions))
            self.assertEqual(waves.shape, (4, 4, 14, n))
            base = m.v.predict(data, choice, (nets, params))[0]
            torch.testing.assert_close(waves[:, 0, :7], base[:, 1, [0,1,2,3,4,7,8]], atol=1.e-6, rtol=1.e-6)
            self.assertLess(float(error.amax()), 1.e-6)
            ref = m.u.at(pair, choice)
            for k in [0, 3, 4, 7, 8, 9, 10, 11, 12, 13]:
                dose = .003 if k < 10 else .012
                actual = m.r.rms(m.h.window(waves[:, :, k]-ref[:, None]))
                expect = dose*m.r.rms(m.h.window(ref))*allow[:, :1, None]
                torch.testing.assert_close(actual, expect[:, None].expand_as(actual), rtol=1.e-5, atol=1.e-6)
            torch.testing.assert_close(waves[:, :, 7]+waves[:, :, 8], 2*ref[:, None].expand(-1,4,-1))

    def test_menu_union_records_new_correct_and_displaced(self):
        hit = torch.zeros(6, 450, 4, 14, dtype=torch.bool)
        ref = torch.zeros(6, 450, 4, dtype=torch.bool)
        hit[0, 0, 0, 8] = True
        hit[0, 1, 3, 7] = True
        hit[0, 1, 3, 0] = True
        hit[0, 2, 3, 11] = True
        ref[0, 0, :] = True
        result = m.compare(ref, hit, "wisig")["methods"]["remote"]
        self.assertEqual(result["nominal"], dict(upper=1, added=1, missed=1, new_both=1, both_harmed=1))
        self.assertEqual(result["large"]["upper"], 1)
