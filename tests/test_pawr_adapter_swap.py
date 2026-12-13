from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_adapter_swap as m


class Swap(TestCase):
    def test_clean_label_is_paired_only_with_its_own_row(self):
        original = torch.arange(450) % 6
        for n in (4, len(m.NAMES)):
            labels = original[:, None].expand(450, n).clone()
            labels[:, 1] = original.roll(1)
            matches = m.classify_matches(labels, original)
            self.assertEqual(matches.shape, (450, n))
            self.assertFalse(matches[:, 1].any())
            self.assertEqual(int(matches.sum()), 450*(n-1))
            with self.assertRaises(ValueError):
                m.classify_matches(labels, original[:, None])

    def test_counterfactual_partition(self):
        fixed = torch.zeros(6, 450, 4, dtype=torch.bool)
        fixed[0, [0, 4], 3] = True
        hits = torch.zeros(6, 450, 20, dtype=torch.bool)
        hits[0, 4:8, 0] = True
        hits[0, :4, 9] = True
        hits[0, [0, 2, 5, 7], 18] = True
        hits[0, [1, 2, 4, 7], 19] = True
        result = m.compare(fixed, hits, "lora")
        self.assertEqual(result["damage"], dict(before=1, repaired=1, introduced=1, extra=3, lost=3))
        self.assertEqual(result["wins"], [1]*4)
        self.assertEqual(result["losses"], [1]*4)

    @torch.no_grad()
    def test_only_one_adapter_changed(self):
        torch.set_num_threads(2)
        torch.manual_seed(45)
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*state[:, :2]
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[1] = False
            menu[1, :, 2] = pair[1]
            data = dict(t=state, pair=pair, menu=menu, allow=allow)
            nets = (m.b.v.c.r.Recovery().eval(), m.b.v.c.r.Recovery().eval())
            fields, x, _ = m.b.v.arm_data(data, 0, nets)
            other = state.clone()
            other[:, 3:] *= -2.j
            a, b, _ = m.b.v.arm_data(dict(data,t=other), 0, nets)
            torch.testing.assert_close(a[:, 0], fields[:, 0])
            torch.testing.assert_close(b[:, 0], x[:, 0])
            width = x.shape[-1]
            def members():
                return [(torch.zeros(width), torch.ones(width), torch.randn(width, 6), torch.zeros(6)) for _ in range(4)]
            params = [[members() for i in range(4)] for role in range(2)]
            params = [m.b.v.c.deploy([bank], 'cpu')[0] for bank in params]
            choice = torch.tensor([0, 1, 1, 0])
            adapter = m.b.Adapter().eval()
            models = ((nets, params), [adapter])
            out, error = m.interventions(data, choice, models)
            self.assertLessEqual(error, 1.e-6)
            self.assertEqual(out.shape, (4, 20, n))
            expected = m.b.predict(data, choice, models)[0]
            torch.testing.assert_close(out[:, :18], expected[:, :, :9].flatten(1, 2), rtol=0, atol=0)
            ref = m.u.at(pair, choice)
            for j in (0, 1):
                one = m.b.Adapter()
                one.load_state_dict(adapter.state_dict())
                for param in one.paths[1-j].parameters():
                    param.zero_()
                trial = m.b.predict(data, choice, ((nets, params), [one]))[0]
                torch.testing.assert_close(out[:, 18+j], trial[:, 1, 0], rtol=1.e-5, atol=1.e-6)
            torch.testing.assert_close(out[1, 18:], ref[1].expand(2, -1))
