from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_private_directions as p


class PrivateDirections(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(31)

    def test_project_within_arm_and_keep_imaginary_component(self):
        for n in (256, 8192):
            a = torch.randn(4, 2, n, dtype=torch.complex64)
            b = 3*a + 1j*a
            d, active = p.separate(a, b)
            self.assertTrue(active.all())
            torch.testing.assert_close(d[:, :, 1], 1j*d[:, :, 0], atol=2.e-6, rtol=1.e-5)
            self.assertFalse(p.separate(a, 3*a)[1].any())
            waves = p.probes(a[:, 0], d)
            self.assertEqual(tuple(waves.shape), (4, 25, n))
            for arm in range(2):
                for axis in range(2):
                    for sign in range(2):
                        for k, level in enumerate(p.DOSES):
                            pos = 1+12*arm+6*axis+3*sign+k
                            torch.testing.assert_close(waves[:, pos]-a[:, 0],
                                (-1)**sign*level*d[:, arm, axis].flatten(1), atol=1.e-6, rtol=1.e-5)

    def test_isolated_reference_and_view_folds(self):
        x = torch.randn(3840, 2, 2, 2, 5)
        y = torch.randn(3840, 2, 2, 2, 2, 3)
        hit = torch.rand(3840, 2, 25) > .5
        valid = torch.ones(3840, 2, dtype=torch.bool)
        group = torch.arange(960).remainder(4).repeat(4)
        fitted, _ = p.fit((x, y, hit, valid, group))
        labels = y.clone()
        labels[group == 1, 0] *= -2
        other, _ = p.fit((x, labels, hit, valid, group))
        for i in range(4):
            for a, b in zip(fitted[0][i][1], other[0][i][1], strict=True):
                torch.testing.assert_close(a, b)
            for a, b in zip(fitted[1][i][3], other[1][i][3], strict=True):
                torch.testing.assert_close(a, b)
        with self.assertRaisesRegex(ValueError, "folds"):
            p.fit((x, y, hit, valid, group.index_fill(0, torch.tensor([34]), 0)))

    def test_marginal_gain_must_pass_in_order(self):
        curves = torch.tensor([[1., 0., 3.], [1., 2., 1.], [1., 2., 3.], [3., 0., -1.]])
        doses = p.select_dose(curves[:, :, None].expand(-1, -1, 4))
        torch.testing.assert_close(doses, torch.tensor([.003, .006, .012, .003]))
        scores = torch.zeros(2, 2, 2, 2, 3, 4)
        scores[..., 0, 0, :, :] = .1
        scores[..., 1, 1, :, :] = .3
        pick, _ = p.actions(scores, torch.tensor([[False, True], [True, False]]))
        self.assertTrue((pick[:, 0] == 0).all())
        self.assertEqual(pick[:, 1].tolist(), [[0, 3], [3, 0]])
        torch.testing.assert_close(pick[:, 1], pick[:, 2])

    def test_deploy_full_packet_and_solo_doses(self):
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*state[:, :2]
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[1] = False
            menu[1, :, 2] = pair[1]
            data = dict(t=state, pair=pair, menu=menu, allow=allow)
            nets = (p.c.r.Recovery().eval(), p.c.r.Recovery().eval())
            fields, x, _ = p.arm_data(data, 0, nets)
            other = state.clone()
            other[:, 3:] *= -2.j
            a, b, _ = p.arm_data(dict(data,t=other), 0, nets)
            torch.testing.assert_close(a[:, 0], fields[:, 0])
            torch.testing.assert_close(b[:, 0], x[:, 0])
            width = x.shape[-1]
            def members():
                return [(torch.zeros(width), torch.ones(width), torch.randn(width, 6), torch.zeros(6)) for _ in range(4)]
            params = [[members() for i in range(4)] for role in range(2)]
            params = [p.c.deploy([bank], 'cpu')[0] for bank in params]
            choice = torch.tensor([0, 1, 1, 0])
            log = []
            waves, missing, energy, _ = p.predict(data, choice, (nets, params), log)
            self.assertEqual(tuple(waves.shape), (4, 3, 18, n))
            self.assertFalse(missing.any())
            self.assertLessEqual(float(log[0][2].max().detach()), 1.e-6)
            ref = p.u.at(pair, choice)
            torch.testing.assert_close(waves[1, :, 0], ref[1].expand(3, -1))
            for key in (0, 3, 4):
                actual = p.h.rms(p.h.window(waves[:, :, key]-ref[:, None]))
                expected = p.h.rms(p.h.window(ref))[:, None]*log[0][1][..., None]*allow[:, :1, None]
                torch.testing.assert_close(actual, expected, atol=1.e-6, rtol=1.e-5)
            torch.testing.assert_close(log[0][0][:, 1], log[0][0][:, 2])
