from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import pawr_split_probe_transfer as p


class ProbeTransferTests(TestCase):
    def setUp(self):
        torch.manual_seed(2273)
        torch.set_num_threads(2)
        self.groups = torch.arange(960).remainder(4).repeat(4)

    def values(self):
        x = torch.randn(3840, 2, 6)
        merit = torch.rand(3840, 2, 25)-.5
        return (x, x.square(), merit, merit > 0, torch.ones(3840, 2, 2)*.003,
                torch.randn(3840, 7), torch.zeros(3840, 3, dtype=torch.bool),
                torch.zeros(3840, dtype=torch.long), self.groups)

    def test_each_packet_and_both_draws_stay_out_of_its_own_fit(self):
        values = self.values()
        role, decisions, _ = p.fit_predict(values)
        hidden = self.groups == 2
        values[2][hidden] += 40.*torch.randn_like(values[2][hidden])
        changed, after, _ = p.fit_predict(values)
        torch.testing.assert_close(role[hidden], changed[hidden])
        torch.testing.assert_close(decisions[hidden], after[hidden])
        self.assertFalse(torch.allclose(decisions[~hidden], after[~hidden]))
        self.groups[-1] = 2
        with self.assertRaisesRegex(ValueError, "folds"):
            p.fit_predict(values)

    def test_transfer_maps_signed_pairs_to_nominal_and_ignores_wide_eval_labels(self):
        values = self.values()
        role = torch.zeros(3840, dtype=torch.long)
        prediction = torch.zeros(3840, 2, 2, 4, 2)
        for a in (0, 1):
            for b in (0, 1):
                prediction.zero_()
                prediction[:, :, 0, :, a] = 1.
                prediction[:, :, 1, :, b] = 1.
                values[3].fill_(False)
                values[3][:, :, 5+2*a+b] = True
                for wide in (True, False):
                    values[3][:, :, 9:] = wide
                    result = p.summarize(values, role, prediction, "wisig")
                    for data in result["versions"].values():
                        self.assertEqual(data["rows"]["100"]["count"], 3840)
                        self.assertEqual(data["rows"]["50"]["exclusive"], 1920)
                        self.assertEqual(data["rows"]["20"]["natural"][0]["delta"], 768)

    def test_correct_probe_contrast_and_calibration_exclusion(self):
        rows = np.arange(1200)
        clean = (1+torch.arange(len(rows))).float()[:, None].expand(-1, 8).to(torch.complex64)
        groups = torch.arange(1200).remainder(4)
        groups[960:] = -1
        def views(*args):
            return clean, clean+1j, clean+2j
        def reader(x):
            self.assertLessEqual(float(x.real.max()), 960.)
            return torch.ones(len(x), 2)
        def grid(y, *args):
            return dict(pair=torch.stack((y, y), 1), raw=torch.stack((y, y), 1), route_features=y.real)
        def arm(data, *args):
            n = len(data["pair"])
            return torch.zeros(n, 4, 1, 8, dtype=torch.complex64), [torch.ones(n, 2)]*4
        with patch.object(torch.Tensor, "cuda", lambda x: x), \
             patch.object(p.d.old.p.s, "fit_groups", return_value=groups), \
             patch.object(p.q.prior.prev, "source_views", views), patch.object(p.d.f, "replicate", views), \
             patch.object(p.d.r, "grid", grid), patch.object(p.r, "arm_data", arm), \
             patch.object(p.q.compact, "forward", lambda *args: args[-1]), \
             patch.object(p.q.study, "classified", lambda t, v, *args: reader(v.flatten(0, 1)).view(len(v), v.shape[1], 2)):
            values = p.measure(None, "lora", {"clean": clean}, rows, None, None, None, None,
                               reader, (), None, 160)
        self.assertEqual(values[2].shape, (3840, 2, 25))
        probe = torch.tensor(p.PROBES, dtype=torch.float32)
        expected = torch.tensor([[2., -2.], [-3., 3.]])
        y = p.targets(probe @ torch.tensor([2., -3.])+8.)
        torch.testing.assert_close(y, expected[:, None].expand(-1, 4, -1))
