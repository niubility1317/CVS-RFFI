from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_coded_segments as c


class CodedSegmentTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(45)

    def test_linear_contrast_even_nuisance_and_independent_arm_order(self):
        signal = torch.zeros(2, 256, dtype=torch.complex64)
        weights = torch.randn(2, 2, 8)
        # Complex I encodes D, Q encodes G. Score actual generated waveforms.
        raw = torch.stack((torch.ones_like(signal), 1j*torch.ones_like(signal)), 1)
        tests = c.probes(signal, c.h.window(raw))
        coordinates = c.sections(tests).mean(-1)/c.AMPLIFY
        score = (coordinates.real*weights[:, None, 0]+coordinates.imag*weights[:, None, 1]).sum(-1)
        torch.testing.assert_close(c.decode(score+.07*score.square()), weights)
        with self.assertRaisesRegex(ValueError, "complementary"):
            c.decode(score[..., :-1])

    def test_no_coded_supervision_from_another_side_or_role(self):
        x = torch.randn(3840, 2, 2, 8, 6)
        y = torch.randn(3840, 2, 2, 8, 2)
        hit = torch.rand(3840, 2, 33) > .5
        valid = torch.ones(3840, 2, dtype=torch.bool)
        fold = torch.arange(960).remainder(4).repeat(4)
        v, stats = c.fit((x, y, hit, valid, fold))
        changed = y.clone()
        changed[fold == 1] *= -5
        u, _ = c.fit((x, changed, hit, valid, fold))
        for j in (0, 1):
            for k in (0, 1):
                for a, b in zip(v[j][k][1], u[j][k][1], strict=True):
                    torch.testing.assert_close(a, b)
        self.assertEqual(len(stats["arms"]), 2)
        with self.assertRaisesRegex(ValueError, "aligned"):
            c.fit((x, y, hit, valid, fold.roll(1).index_fill(0, torch.tensor([3]), 1)))

    def test_deployed_coverage_energy_solo_endpoints_and_signs(self):
        net = c.r.Recovery().eval()
        for n in (256, 8192):
            t = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = t[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[1] = False
            menu[:, :, 2] += c.DOSE*t[:, :2]*allow[:, :, None]
            data = dict(t=t, pair=pair, menu=menu, allow=allow)
            arms, x = c.arm_data(data, 0, net)
            self.assertEqual(tuple(arms.shape[:2]), (4, 2))
            copy = t.clone()
            copy[:, 3:] *= -1.j
            alt, evidence = c.arm_data(dict(data, t=copy), 0, net)
            torch.testing.assert_close(arms[:, 0], alt[:, 0])
            torch.testing.assert_close(x[:, 0], evidence[:, 0])
            def dummy(k):
                return [(torch.zeros(k), torch.ones(k), torch.randn(k, 1), torch.zeros(1)) for _ in range(4)]
            params = [[dummy(x.shape[-1]//2), dummy(x.shape[-1])] for _ in range(2)]
            choice = torch.tensor([0, 0, 1, 1])
            track = []
            w, missing, dose, _ = c.predict(data, choice, (net, params), track)
            self.assertEqual(tuple(w.shape), (4, 3, 18, n))
            ref = c.u.at(pair, choice)
            self.assertFalse(missing.any())
            torch.testing.assert_close(w[1, :, 0], ref[1].expand(3, -1))
            actual = c.h.rms(c.h.window(w[:, :, 0]-ref[:, None]))
            desired = c.DOSE*c.h.rms(c.h.window(ref))*allow[:, :1]
            torch.testing.assert_close(actual, desired[:, None].expand_as(actual), atol=1e-6, rtol=1e-5)
            self.assertTrue((track[0][1][:, 0] == track[0][1][:, 0, :, :1]).all())
            for j in (3, 4, 5, 6):
                torch.testing.assert_close(c.h.rms(c.h.window(w[:, :, j]-ref[:, None])), actual,
                                           atol=1.e-6, rtol=1.e-5)
            self.assertTrue((dose[:, :, -1] == 0).all())
