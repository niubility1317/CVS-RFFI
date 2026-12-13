from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_crossed_frames as m


class CrossedFrames(TestCase):
    def test_credit_drops_only_the_specified_path(self):
        x = torch.zeros(6, 450, len(m.NAMES), dtype=torch.bool)
        y = torch.zeros(6, 450, 4, dtype=torch.bool)
        def mark(k, n):
            x[0, :n, m.NAMES.index(k)] = True
        mark("D25_G26_full", 19)
        mark("D25_G26_dropD", 9)
        mark("D25_G26_dropG", 17)
        mark("solo_G26", 11)
        mark("solo_D25", 18)
        mark("endpoint_D25", 14)
        mark("endpoint_G26", 10)
        mark("D17_G26_full", 21)
        mark("D25_G17_full", 16)
        score = m.compare(y,x,"lora")["methods"]["D25_G26"]
        for k, expected in (("natural", [10, 2]), ("matched", [8, 1]),
                            ("whole", [9, 5]), ("upgrades", [-2, 3])):
            self.assertEqual([v["delta"] for v in score[k]], expected)

    @torch.no_grad()
    def test_all_pair_orders_and_endpoints(self):
        torch.manual_seed(107)
        torch.set_num_threads(2)
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*state[:, :2]
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[1] = False
            menu[1, :, 2] = pair[1]
            data = dict(t=state, pair=pair, menu=menu, allow=allow)
            nets = (m.c.v.c.r.Recovery().eval(), m.c.v.c.r.Recovery().eval())
            fields, x, _ = m.c.v.arm_data(data, 0, nets)
            other = state.clone()
            other[:, 3:] *= -2.j
            a, b, _ = m.c.v.arm_data(dict(data,t=other), 0, nets)
            torch.testing.assert_close(a[:, 0], fields[:, 0])
            torch.testing.assert_close(b[:, 0], x[:, 0])
            width = x.shape[-1]
            def members():
                return [(torch.zeros(width), torch.ones(width), torch.randn(width, 6), torch.zeros(6)) for _ in range(4)]
            params = [[members() for i in range(4)] for role in range(2)]
            params = [m.c.v.c.deploy([bank], 'cpu')[0] for bank in params]
            choice = torch.tensor([0, 1, 1, 0])
            versions = [m.c.SpectralPair(k) for k in m.c.VARIANTS[1:]]
            models = (nets, params), versions
            tests, error = m.interventions(data, choice, models)
            self.assertEqual(tuple(tests.shape), (4, 67, n))
            self.assertEqual(len(set(m.NAMES)), 67)
            self.assertLess(error, 1.e-6)
            old = m.c.predict(data, choice, models)[0]
            ref = m.u.at(pair, choice)
            def field(name):
                return tests[:, m.NAMES.index(name)]
            for j, num in enumerate(m.FAMILIES):
                key = "original"+num if j else "D17_G17_full"
                torch.testing.assert_close(field(key), old[:, j, 0], atol=1.e-6, rtol=1.e-6)
                for k, p in zip(("solo_D","solo_G","endpoint_D","endpoint_G"), (4, 3, 5, 6)):
                    torch.testing.assert_close(field(k+num), old[:, j, p], atol=1.e-6, rtol=1.e-6)
            for key in m.PAIRS:
                left,right = key.split("_")
                data_d = field("solo_"+left)-ref
                data_g = field("solo_"+right)-ref
                joint = field(key+"_full")-ref
                a = field(key+"_dropG")-ref
                b = field(key+"_dropD")-ref
                torch.testing.assert_close(joint, a+b, atol=1.e-6, rtol=1.e-5)
                for solo, actual in ((data_d, a), (data_g, b)):
                    self.assertLess(float((m.h.window(solo)*m.r.rms(m.h.window(actual))-
                                            m.h.window(actual)*m.r.rms(m.h.window(solo))).abs().amax()), 1.e-6)
                self.assertEqual(int(joint[1].abs().count_nonzero()), 0)
