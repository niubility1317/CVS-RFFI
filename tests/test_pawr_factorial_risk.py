from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_factorial_risk as m


class FactorialRisk(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(69)

    def test_physical_folds_and_counterfactuals(self):
        folds = torch.arange(960).remainder(4).repeat(4)
        x = torch.randn(3840, 2, 2, 2, 5)
        z = torch.randn(3840, 2, 10)
        margin = torch.randn(3840, 2, 25)
        allow = torch.ones(3840, 2, dtype=torch.bool)
        bank, stats = m.fit((x, z, margin > 0, margin, allow, folds))
        self.assertEqual(tuple(bank[1][2][1][2].shape), (10, 32))
        self.assertEqual(len(stats['possible']), 2)
        folds[3000] = 2
        with self.assertRaises(ValueError):
            m.fit((x, z, margin > 0, margin, allow, folds))

    def test_probe_order_and_marginal_loss(self):
        fields = torch.randn(4, 2, 2, 8, 32, dtype=torch.complex64)
        ref = torch.randn(4, 256, dtype=torch.complex64)
        fields = fields/m.r.rms(fields)*m.r.rms(m.h.window(ref))[:, None, None]
        waves = m.probes(ref, fields)
        self.assertEqual(waves.shape, (4, 25, 256))
        torch.testing.assert_close(waves[:, 0], ref)
        torch.testing.assert_close(waves[:, 4], ref-m.DOSE*fields[:, 0, 1].flatten(-2))
        torch.testing.assert_close(waves[:, 7], ref+m.DOSE*fields[:, 1, 1].flatten(-2))
        for i, j in ((0, 2), (2, 3), (3, 0)):
            y = m.choices(fields)
            value = m.b.combine(torch.stack((y[:, 0, i], y[:, 1, j]), 1), ref).sum(1)
            torch.testing.assert_close(waves[:, 9+4*i+j], ref+value.flatten(-2))
        margin = torch.zeros(3, 25)
        margin[:, 3] = 1.
        margin[:, 9] = -1.
        solo, joint = m.effects(margin > 0, margin)
        self.assertTrue((joint[:, 16] < joint[:, 0]).all())
        self.assertTrue((joint[:, 24:28] < 0).all())
        self.assertTrue((solo[:, 0, 2] > 0).all())

    def test_guarded_prefers_stable_and_honors_availability(self):
        old = torch.tensor([[0, 2], [1, 0]])
        table = torch.zeros(2, 32, 4)
        scores = torch.zeros(2, 2, 8, 4)
        table[:, 15] = 1.
        table[:, 31] = 2.
        table[:, 21] = torch.tensor([8., 0., 0., 0.])
        pick, solo = m.actions(scores, table, torch.tensor([[True, True], [False, True]]), old)
        self.assertEqual(pick[:, 2].tolist(), [[3, 3], [1, 0]])
        self.assertTrue(torch.equal(solo[:, 2], old))

    @torch.no_grad()
    def test_control_and_solo_on_both_lengths(self):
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
            def group(width, outputs):
                return [(torch.zeros(width), torch.ones(width), torch.randn(width, outputs),
                         torch.zeros(outputs)) for _ in range(4)]
            dim = m.pair_cues(fields, x).shape[1]
            bank = [[group(2*width, 8), group(2*width, 8), group(dim, 32)] for _ in range(2)]
            log = []
            out = m.predict(data, choice, ((nets, params), bank), log)
            original = m.v.predict(data, choice, (nets, params))
            for a0, b0 in zip(out, original, strict=True):
                torch.testing.assert_close(a0[:, 0], b0[:, 1], rtol=0, atol=0)
            self.assertFalse(out[1].any())
            self.assertLess(float(log[0][1].max()), 1.e-6)
            torch.testing.assert_close(out[0][1, :, 0], pair[1, 1].expand(4, -1))
            torch.testing.assert_close(out[0][:, 1, 3:5], out[0][:, 1, 5:7])
            same = m.role(data, 0, (nets, params), bank[0])[1][:, :, 1]
            changed = state.clone()
            changed[:, 3:] *= -2j
            after = m.role(dict(data, t=changed), 0, (nets, params), bank[0])[1][:, :, 1]
            torch.testing.assert_close(same, after)
