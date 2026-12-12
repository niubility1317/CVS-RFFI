"""Validate the actual complex-waveform risk, permutation and fixed-dataset controls."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_joint_waveform as j


class CoupledWaveformTest(unittest.TestCase):
    def test_complex_cross_terms_and_permutation(self):
        gen = torch.Generator().manual_seed(97)
        atoms = torch.randn(4, 8, 12, 32, generator=gen, dtype=torch.complex64)
        atoms[:, :, 6:] += .7 * atoms[:, :, :6]
        a, b = torch.randn(2, 4, 8, 6, generator=gen).unbind()
        c, valid = j.compose(a, b, j.inner(atoms))
        edits = j.lifted(atoms, c)
        self.assertTrue(valid.any())
        torch.testing.assert_close(edits[:, :, 0], edits[:, :, 1] + edits[:, :, 2])
        norms = j.rms(edits[:, :, (0, 3, 4, 5, 6, 7)])
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=4e-6, rtol=1e-5)
        swapped = atoms.roll(6, dims=2)
        rev, ok = j.compose(b, a, j.inner(swapped))
        self.assertTrue(torch.equal(valid, ok))
        torch.testing.assert_close(j.lifted(swapped, rev), edits[:, :, (0, 2, 1, 4, 3, 6, 5, 7)])
        x, y, ref = torch.randn(3, 4, 256, generator=gen, dtype=torch.complex64)
        gram, target, *_ = j.u.sufficient(atoms, ref, x, y, False)
        mag = j.rms(j.window(y)).clamp_min(.01)[..., None]
        truth = j.window(x) * j.weak.local_reference(x, ref)
        r = j.window(ref)
        residual, envelope = (truth-r)/mag, (truth.abs()-r.abs())/mag
        step = edits[:, :, 0] * .004
        radial = (step * (r/r.abs().clamp_min(.04)).conj()).real
        direct = ((step-residual).abs().square()-residual.abs().square()
                  + .4 * ((radial-envelope).square()-envelope.square())).mean(-1)
        vector = .004 * c[:, :, :1]
        via_basis = ((vector @ gram - 2*target[:, :, None])*vector).sum(-1).squeeze(-1)
        torch.testing.assert_close(direct, via_basis, rtol=2e-4, atol=1e-6)

    def test_trajectory_and_near_cancellation(self):
        x = torch.ones(1, 256, dtype=torch.complex64)
        phase = torch.arange(8).repeat_interleave(32) * .21 + .45
        ref = 1.2 * x * torch.exp(1j*phase)
        torch.testing.assert_close(j.trajectory_target(x, ref), j.window(ref))
        atoms = torch.ones(1, 8, 12, 32, dtype=torch.complex64)
        atoms[:, :, 6:] *= -1
        z = torch.ones(1, 8, 6)
        c, valid = j.compose(z, z, j.inner(atoms))
        self.assertFalse(valid.any())
        self.assertTrue(c.isfinite().all())

    def test_reference_rejects_cross_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"runs"/j.PARENT
            root.mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(j.PARENT_COMMIT)
            mock = dict(side="lora", seed=j.u.SEED, fit=960, calibration=240)
            with patch.object(torch, "load", return_value=mock):
                with self.assertRaisesRegex(ValueError, "Wrong source roles"):
                    j.load_reference(Path(tmp), "wisig")
