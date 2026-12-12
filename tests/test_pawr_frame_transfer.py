"""Physical alignment, inference independence and source-U role tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import pawr_split_frame_transfer as f


class FrameTransferTest(unittest.TestCase):
    def test_paired_operator_reproduces_realized_waveform(self):
        gen = torch.Generator().manual_seed(61)
        x = torch.randn(21,256, generator=gen, dtype=torch.complex64)
        basis = f.eigenbasis(x)
        t = torch.randn(21,5,256, generator=gen, dtype=torch.complex64)
        for key in f.PATHS:
            samples = f.regression_samples(t,x,key,basis)
            gram = f.moments(samples)
            beta = f.fit_operator(gram)
            params = {key:torch.stack((beta, beta),-1)}
            out = f.update(t,key,basis,params)
            end,z,size,_ = f.inputs(t,key,basis)
            ph = f.phase(z,f.frames(f.unit(x)))
            projected = (samples[...,:-1]*beta).sum(-1)
            diff = f.inverse(projected.reshape_as(z),key,basis)*ph.conj()*size
            diff = diff.flatten(-2)
            cap = .50 if key=="interference" else .16
            scale = (cap*f.rms(end)/f.rms(diff).clamp_min(1e-7)).clamp_max(1.)
            torch.testing.assert_close(out[:,2],end+diff*scale[:,None])
            torch.testing.assert_close(out[:,3]-end,.25*(out[:,2]-end))
            if key=="interference":
                changed = t.clone()
                changed[:,1:] *= 3j
                torch.testing.assert_close(f.update(changed,key,basis,params),out)

    def test_fit_decisions_keep_calibration_blind(self):
        rows = np.arange(1200)[::-1].copy()
        bank = dict(clean=torch.arange(1200).reshape(-1,1).to(torch.complex64),
                    source_group_rows=np.arange(1200)%5)
        first = f.u.balanced.folds(bank["source_group_rows"][rows])[0][1]
        allowed = set(rows[first[:960]].tolist())
        readings = []
        def reader(y):
            readings.extend(y.real[:,0].tolist())
            return torch.stack((y.real[:,0],y.imag[:,0]),1)
        def views(project,side,bank,rows):
            return [bank['clean'][rows.tolist()]]*3
        with (patch.object(torch.Tensor,"cuda",lambda t:t),
              patch.object(torch.Tensor,"numpy",side_effect=RuntimeError("No NumPy bridge")),
              patch.object(f.q.prior.prev,"source_views",views),
              patch.dict(f.q.dual.identity.CLASSES_PER_SIDE,{"wisig":2}),
              patch.object(f.weak,"stages",lambda p,s,y:(None,None,y)),
              patch.object(f,"menu_for",lambda t,params:t[:,None,None].expand(-1,3,4,-1)),
              patch.object(f,"evidence",lambda t,z:z.real[:,:,:,0])):
            _,v,group,view=f.gate_data(None,"wisig",(None,None),bank,rows,None,reader,48)
        self.assertEqual(len(readings),960*(1+3*12))
        self.assertEqual(set(readings),allowed)
        self.assertTrue(torch.equal(v.isfinite().flatten(1).all(1),group>=0))
        self.assertEqual(int(((group<0)&(view==0)).sum()),240)

    def test_reject_wrong_checkpoint_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"runs"/f.PARENT
            root.mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(f.COMMIT)
            payload = dict(side="lora",mode=f.j.VARIANTS[0],seed=f.j.SEED,steps=f.j.STEPS)
            with patch.object(torch,"load",return_value=payload):
                with self.assertRaisesRegex(ValueError,"Mismatched"):
                    f.load_parent(Path(tmp),"wisig")
