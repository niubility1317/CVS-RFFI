from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import pawr_split_signed_response as r


class ResponseTests(TestCase):
    def setUp(self):
        torch.manual_seed(2263)
        torch.set_num_threads(2)

    def test_teacher_uses_only_decision_role_without_numpy_bridge(self):
        rows = np.arange(1200)
        clean = torch.arange(1200).float()[:, None].expand(-1, 8).to(torch.complex64)
        groups = torch.arange(1200).remainder(4)
        groups[960:] = -1
        def views(*args):
            return (clean, clean+1j, clean+2j)
        def teacher(x):
            self.assertLess(float(x.real.max()), 960.)
            return torch.ones(len(x), 2)
        def grid(x, *args):
            teacher(x)
            return dict(pair=torch.stack((x, x), 1), allow=torch.ones(len(x), 2, dtype=torch.bool))
        def arm(data, *args):
            n = len(data["pair"])
            return torch.zeros(n, 4, 1, 8, dtype=torch.complex64), [torch.ones(n, 2)]*4
        with patch.object(torch.Tensor, "cuda", lambda x: x), \
             patch.object(torch.Tensor, "__array__", side_effect=AssertionError("Unexpected bridge")), \
             patch.object(r.d.old.p.s, "fit_groups", return_value=groups), \
             patch.object(r.q.prior.prev, "source_views", views), patch.object(r.d.f, "replicate", views), \
             patch.object(r.d.r, "grid", grid), patch.object(r, "arm_data", arm), \
             patch.object(r.q.study, "classified", lambda t, v, *a: teacher(v.flatten(0, 1)).view(len(v), 25, 2)):
            values = r.measure(None, "wisig", {"clean": clean}, rows, None, None, None, None,
                               teacher, None, 160)
        self.assertEqual(values[-4].shape, (3840, 2, 25))
        torch.testing.assert_close(values[-1], groups[:960].repeat(4))

    def test_exact_signed_and_pair_interventions(self):
        x = torch.tensor(r.PROBES, dtype=torch.float32)
        linear, quadratic, cross = torch.randn(4), torch.randn(4), torch.randn(6)
        interactions = torch.stack([x[:, i]*x[:, j] for i, j in r.PAIRS], -1)
        merit = .5 + x@linear + x.square()@quadratic + interactions@cross
        main, mixed = r.gate_targets(merit)
        torch.testing.assert_close(main[:, 0], linear)
        torch.testing.assert_close(main[:, 1], quadratic)
        torch.testing.assert_close(mixed, cross)

    def test_recalculation_excludes_all_evidence_about_absent_arm(self):
        values = [torch.randn(7, 4 if i < 4 else 2, 4) for i in range(10)]
        for arm in (2, 3):
            baseline = r.coefficients(values, drop=arm)
            self.assertFalse(baseline[..., arm].any())
            perturbed = [x.clone() for x in values]
            perturbed[arm] *= 50.
            for k, pair in enumerate(r.PAIRS):
                if arm in pair:
                    perturbed[k+4] += 83.
            torch.testing.assert_close(r.coefficients(perturbed, drop=arm), baseline)
            self.assertFalse(torch.allclose(r.coefficients(perturbed), r.coefficients(values)))

    def test_fold_mismatch_and_wrong_parent_side_fail(self):
        x = torch.zeros(3840, 2, 3)
        y = torch.zeros(3840, 2, 25)
        groups = torch.arange(960).remainder(4).repeat(4)
        groups[1200] = -1
        with self.assertRaisesRegex(ValueError, "folds"):
            r.fit((x, x, x, x, y, y.bool(), x[..., 0].bool(), groups))
        with TemporaryDirectory() as td:
            root = Path(td)/"runs"/r.PARENT
            (root/"wisig").mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(r.COMMIT)
            torch.save(dict(mode="marginal", side="lora", train=1800, seed=r.h.SEED,
                            steps=r.h.STEPS), root/"wisig/marginal.pt")
            with self.assertRaisesRegex(ValueError, "Wrong source"):
                r.frozen(Path(td), "wisig")
