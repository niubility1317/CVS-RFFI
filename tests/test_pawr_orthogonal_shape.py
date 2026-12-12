from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_orthogonal_shape as h


class ShapeTests(TestCase):
    def setUp(self):
        torch.manual_seed(43)
        torch.set_num_threads(2)

    def test_feature_differential_matches_actual_shape_change(self):
        for n in (32, 128):
            x = torch.randn(2, 4, n, dtype=torch.complex128)
            atoms = torch.randn(2, 4, 2, n, dtype=x.dtype)
            shape, jac = h.local_shape(x, atoms)
            eps = 1.e-5
            for j in range(2):
                plus, minus = (h.local_shape(x+k*eps*atoms[:, :, j]) for k in (1, -1))
                torch.testing.assert_close(jac[:, :, j], (plus-minus)/(2*eps), atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(h.local_shape(2.1j*x), shape, atol=1e-7, rtol=1e-6)

    def test_common_subspace_and_isolated_inputs(self):
        for n in (256, 8192):
            states = torch.randn(5, 5, n, dtype=torch.complex64)
            ref = states[:, 2]
            axis = .003*h.window(states[:, 1])
            basis, _, features = h.basis(states, ref, axis)
            gram = h.real_gram(basis)
            self.assertLess(gram[..., :2, 2:].abs().max(), 3.e-6)
            # G's parameters must not influence the measurement or D's own evidence.
            different = states.clone()
            different[:, 3:] *= -1.6j
            other, _, f = h.basis(different, ref, axis)
            torch.testing.assert_close(other[:, :, :7], basis[:, :, :7])
            for k in (0, 1, 3):
                torch.testing.assert_close(features[k], f[k])
            self.assertFalse(torch.allclose(features[2], f[2]))
            step = h.components(7*torch.randn_like(gram[..., 0]), gram, basis, h.rms(h.window(ref)))
            self.assertLess((h.rms(step.sum(2))/h.rms(h.window(ref))).max(), h.RADIUS+1e-6)

    def test_refit_skips_removed_predictor_and_renormalizes(self):
        states = torch.randn(3, 5, 256, dtype=torch.complex64)
        ref = states[:, 2]
        prep = h.basis(states, ref, .003*h.window(states[:, 1]))
        model = h.Recovery([v.shape[-1] for v in prep[2][:3]])
        for module in model.arms:
            torch.nn.init.normal_(module.out[-1].weight, std=.1)
        y = model(prep[2], drop=2)
        self.assertFalse(y[..., 7:].any())
        old = h.corrections(model, prep, torch.ones(3, dtype=torch.bool))[1]
        torch.nn.init.normal_(model.arms[2].out[-1].weight, std=.3)
        new = h.corrections(model, prep, torch.ones(3, dtype=torch.bool))[1]
        torch.testing.assert_close(old[:, 1], new[:, 1])
        self.assertFalse(torch.allclose(old[:, 0], new[:, 0]))

    def test_foreign_cached_records_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"runs"/h.prior.PARENTS["time_conditional"][0]/"wisig"
            folder.mkdir(parents=True)
            for side, ids in (("lora", torch.arange(4)), ("wisig", torch.arange(4).roll(1))):
                torch.save(dict(side=side, group=0, seed=h.a.SEED, ids=ids), folder/"views-0.pt")
                with self.assertRaisesRegex(ValueError, "physical"):
                    next(h.views(Path(tmp), "wisig", {"physical_u_rows": torch.arange(4)}, torch.arange(4), 0))
