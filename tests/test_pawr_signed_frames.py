"""Counterfactual controls for intervention polarity, phase and paired source roles."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import torch
import numpy as np

from experiments.pamf_lora_main import pawr_split_signed_frames as s


class SignedFramesTest(unittest.TestCase):
    def test_actual_doses_and_phase_in_both_coordinates(self):
        gen = torch.Generator().manual_seed(55)
        for n in (256,8192):
            z = torch.randn(5,3,4,n, dtype=torch.complex64,generator=gen)
            cases,valid = s.shapes(z)
            self.assertTrue(valid.all())
            start = cases[:,:,:1]
            torch.testing.assert_close(cases[:,:,1::2]-start,start-cases[:,:,2::2])
            for i,dose in enumerate((.003,.012)*3):
                frac = s.rms(cases[:,:,1+2*i]-cases[:,:,0])/s.rms(cases[:,:,0])
                torch.testing.assert_close(frac,torch.full_like(frac,dose),rtol=1e-4,atol=2e-7)
            relative = cases[:,:,5:]*start.conj()
            self.assertTrue((relative.real>=0).all())
            self.assertLess(relative.imag.abs().max().item(),3e-6)
            donor = z.clone()
            donor[:,2] *= 1j
            torch.testing.assert_close(s.shapes(donor)[0],cases)
            z[:,0,2] = z[:,0,0]
            off,ok = s.shapes(z)
            self.assertFalse(ok[:,0].any())
            torch.testing.assert_close(off[:,0],off[:,0,:1].expand_as(off[:,0]))

    def test_replica_groups_and_no_calibration_in_fit(self):
        rows=np.arange(1200)
        for m in (5,15):
            g=s.fit_groups(dict(source_group_rows=rows % m),rows)
            self.assertEqual(torch.bincount(g+1).tolist(),[240]*5)
        group = g[g>=0].repeat(4)
        group[965] = -1
        with self.assertRaisesRegex(ValueError,"matched draws"):
            s.fit((None,None,torch.zeros(3840),None,group))

    def test_same_source_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/"runs"/s.PARENT
            parent.mkdir(parents=True)
            (parent/"CODE_COMMIT").write_text(s.COMMIT)
            with patch.object(torch,"load",return_value=dict(side="wisig",seed=s.f.SEED)):
                with self.assertRaisesRegex(ValueError,"source side"):
                    s.parent_models(Path(tmp),"lora")
