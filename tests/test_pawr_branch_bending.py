from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_branch_bending as m


class BranchBending(TestCase):
    def test_no_active_clean_has_no_defined_cosine(self):
        import json
        n = 13*450
        active = torch.ones(n, dtype=torch.bool)
        active[:450] = False
        audit = m.audit([(active, torch.zeros(n, 4), torch.ones(n, 4, 2), torch.ones(n, 4))])
        json.dumps(audit, allow_nan=False)
        for key in m.VARIANTS:
            self.assertIsNone(audit["clean"][key]["cos_arms"])
            self.assertIsNone(audit["clean"][key]["cos_to_parent"])
            self.assertEqual(audit["redraw"][key]["active"], 2700)

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_limits_and_rotation(self):
        u = torch.randn(6, 8, 32, dtype=torch.complex64)
        u = u/m.r.rms(u)
        v = m.bend(u, 30j*u)
        torch.testing.assert_close(m.r.rms(v), torch.ones_like(m.r.rms(v)))
        self.assertGreater(float(m.product(u, v).amin()), .838)
        torch.testing.assert_close(m.bend(u, -2*u), u, atol=1e-6, rtol=1e-5)
        self.assertGreater(float(m.product(v, 1j*u).amin()), .53)

    def test_grouping_and_gradients(self):
        n = 256
        x = torch.randn(6, 2, 5, n, dtype=torch.complex64)
        terms = torch.randn(6, 2, 2, 3, n, dtype=torch.complex64)
        prior = torch.randn(6, 2, 2, 2, 8, 32, dtype=torch.complex64)
        prior = prior/m.r.rms(prior)*m.DOSE
        states, ref, solo, target = m.sample((x, terms, prior), torch.Generator().manual_seed(3), 4, 'cpu')
        torch.testing.assert_close(ref[0::4], states[0::4, 2])
        torch.testing.assert_close(ref[3::4], states[3::4, 4])
        torch.testing.assert_close(states[1::4], states[3::4])
        net = m.Adapter()
        for mode in m.VARIANTS[1:]:
            net.zero_grad()
            value = net(states, ref, solo)
            loss = m.loss_terms(value, solo, target, ref, mode)
            loss.backward()
            for path in net.paths:
                for layer in path.parameters():
                    self.assertTrue(torch.isfinite(layer.grad).all())
                    self.assertGreater(float(layer.grad.abs().sum()), 0.)
        altered = states.clone()
        altered[:, 3:] *= -2.j
        solo2 = solo.clone()
        solo2[:, 1] *= -1
        torch.testing.assert_close(net(altered, ref, solo2)[:, 0], value[:, 0])

    def test_signed_gain_and_penalty(self):
        ref = torch.ones(4, 256, dtype=torch.complex64)
        unit = torch.ones(4, 2, 8, 32, dtype=torch.complex64)
        good = m.DOSE*unit
        bad = -good
        err = unit[:, :1]*.01
        self.assertTrue((m.advantage(good, err, ref) > 0.).all())
        self.assertTrue((m.advantage(bad, err, ref) < 0.).all())
        a, b, c = [m.loss_terms(bad, good, err, ref, key) for key in m.VARIANTS[1:]]
        self.assertLess(a, b)
        self.assertLess(b, c)

    @torch.no_grad()
    def test_native_lengths_dose_and_identical_control(self):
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
            log = []
            adapter = m.Adapter()
            out = m.predict(data, choice, ((nets, params), [adapter]), log)
            original = m.v.predict(data, choice, (nets, params))
            for a0, b0 in zip(out, original, strict=True):
                torch.testing.assert_close(a0[:, 0], b0[:, 1], rtol=0, atol=0)
            self.assertFalse(out[1].any())
            self.assertLess(float(log[0][1].max()), 1.e-6)
            torch.testing.assert_close(out[0][1, 1, 0], pair[1, 1])
            torch.testing.assert_close(out[0][:, 1, 3:5], out[0][:, 1, 5:7])
            self.assertGreater(float(log[0][2][allow[:, 0]].amin()), .837)
