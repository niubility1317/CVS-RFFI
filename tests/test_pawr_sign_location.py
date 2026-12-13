from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.pamf_lora_main import pawr_segment_effects as credit
from experiments.pamf_lora_main import pawr_signed_interventions as audit
from experiments.pamf_lora_main import pawr_split_sign_location as s


class SignLocationTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2313)

    def test_original_gate_and_amplitude_preservation(self):
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += s.c.DOSE*state[:, :2]
            allow = torch.ones(4, 2, dtype=torch.bool)
            allow[2] = False
            menu[2, :, 2] = pair[2]
            inputs = dict(t=state, pair=pair, allow=allow, menu=menu)
            model = s.c.r.Recovery().eval()
            raw, cues = s.c.arm_data(inputs, 0, model)
            def heads(k):
                return [(torch.zeros(k), torch.ones(k), torch.randn(k, 1), torch.zeros(1)) for _ in range(4)]
            gates = [[heads(cues.shape[-1]//2), heads(cues.shape[-1])] for _ in range(2)]
            choices = torch.tensor([0, 1, 0, 1])
            ref = s.u.at(pair, choices)
            outputs, error = s.interventions(inputs, choices, (model, gates))
            self.assertLessEqual(float(error.detach()), 1.e-6)
            old = s.c.predict(inputs, choices, (model, gates))[0]
            for k, v in (("v14", 1), ("pooled", 0)):
                torch.testing.assert_close(outputs[:, 0, s.NAMES.index(k)], old[:, v, 0], rtol=0., atol=0.)
            d = outputs-ref[:, None, None]
            torch.testing.assert_close(d[:, :, 0], -d[:, :, 3], rtol=1.e-4, atol=1.e-6)
            torch.testing.assert_close(d[:, :, 1], -d[:, :, 2], rtol=1.e-4, atol=1.e-6)
            torch.testing.assert_close(d[2], torch.zeros_like(d[2]))
            torch.testing.assert_close(d[:, 3], 8*d[:, 0], rtol=1.e-4, atol=3.e-6)
            torch.testing.assert_close(d[:, 0, 10], old[:, 1, 6]-ref)
            torch.testing.assert_close(d[:, 0, 11], old[:, 1, 5]-ref)

    def test_changed_locations_keep_both_arm_sign_counts(self):
        values = torch.randint(0, 2, (4, 3, 2, 8))*2.-1
        moves = dict(zip(s.NAMES, s.directions(values).unbind(1), strict=True))
        a, b = moves["v14"].unbind(1)
        torch.testing.assert_close(moves["invert_d"], torch.stack((-a, b), 1))
        torch.testing.assert_close(moves["invert_g"], torch.stack((a, -b), 1))
        torch.testing.assert_close(moves["v14"].sum(-1), moves["shift_half"].sum(-1))
        torch.testing.assert_close(moves["v14"].roll(4, -1), moves["shift_half"])
        self.assertTrue((moves["plus_minus"][:, 0] == 1).all())
        self.assertTrue((moves["plus_minus"][:, 1] == -1).all())

    def test_four_interventions_must_agree_on_one_observation(self):
        full = torch.tensor([True, True, False, False, True])
        control = torch.tensor([[False]*4, [False, False, True, False], [True]*4,
                                [False, True, True, True], [False]*4])
        ref = torch.tensor([True, True, True, False, False])
        def pad(x):
            y = torch.zeros((2700, *x.shape[1:]), dtype=torch.bool)
            y[:5] = x
            return y.view(6, 450, *x.shape[1:])
        outcome = credit.gains(*map(pad, (full, control, ref, ref, ref)))
        self.assertEqual([outcome[k] for k in ("all_four", "novel", "ref_already", "lost_four", "damage_both")],
                         [2, 1, 1, 1, 1])

    def test_opportunity_categories_do_not_double_count_skips_or_signs(self):
        hit = torch.zeros(8, 4, 12, dtype=torch.bool)
        ref = torch.zeros(8, dtype=torch.bool)
        hit[0, 0, 1] = hit[1, 1, 0] = True
        hit[2, 0, 3] = hit[2, 2, 0] = True
        hit[3, 1, 2] = hit[4, 0, 5] = True
        hit[6, 0, 0] = ref[7] = True
        check = audit.partition(hit, ref)
        self.assertEqual(list(check["misses"].values()), [1]*6)
        self.assertEqual(check["all_controls_upper"], 7)
        self.assertEqual((check["could_skip"], check["new_over_ref"]), (1, 1))
        hit[0, 3, 0] = True
        cross = audit.orientation(hit)["d"]
        self.assertEqual((cross[3]["same"], cross[3]["reversed"]), (0, 1))

    def test_wrong_epoch_or_domain_rejected_before_decision_use(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"runs"/s.c.PARENT
            (root/"wisig").mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(s.c.COMMIT, encoding="utf8")
            torch.save(dict(mode="local", side="lora", seed=s.c.p.SEED, steps=s.c.p.STEPS, train=1800),
                       root/"wisig"/"local.pt")
            with self.assertRaisesRegex(ValueError, "Incorrect endpoint"):
                s.c.frozen(Path(temp), "wisig")
