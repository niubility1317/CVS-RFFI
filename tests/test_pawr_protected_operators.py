import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_protected_operators as p


class ProtectedOperatorTest(unittest.TestCase):
    def test_free_soft_and_null_responses(self):
        gen=torch.Generator().manual_seed(20)
        raw=torch.randn(81,15,5,generator=gen,dtype=torch.complex64)
        gram=p.f.moments(raw)
        fit,leak=p.constrained(gram,gram)
        torch.testing.assert_close(fit[:,:,0],p.f.fit_operator(gram))
        self.assertLess(leak[-1],1e-6)
        self.assertAlmostEqual(leak[1]/leak[0],.5)
        clean=raw[:,:,0]+raw[:,:,-1]
        correction=(raw[:,:,:-1]*fit[None,:,:,2]).sum(-1)
        self.assertLess((clean.conj()*correction).mean(0).abs().max().item(),1e-5)
        torch.testing.assert_close(fit[:,:,1],.5*(fit[:,:,0]+fit[:,:,2]))

    def test_no_cross_support_on_opposed_updates(self):
        gen=torch.Generator().manual_seed(51)
        for width in (256,8192):
            z=torch.randn(4,width,dtype=torch.complex64,generator=gen)
            other=torch.randn(4,width,dtype=torch.complex64,generator=gen)
            for weighted in (True,False):
                a,b=p.support(z,other,weighted)
                torch.testing.assert_close(p.rms(a+b),p.rms(z))
            a,b=p.support(z,-z,True)
            torch.testing.assert_close(a,z)
            torch.testing.assert_close(b,torch.zeros_like(b))

    def test_own_source_and_training_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"runs"/p.PARENT
            path.mkdir(parents=True)
            (path/"CODE_COMMIT").write_text(p.COMMIT)
            state=dict(side="wisig",seed=p.r.SEED,parent=p.r.PARENT,actions=p.r.ACTIONS)
            with patch.object(torch,"load",return_value=state),self.assertRaisesRegex(ValueError,"Wrong paired"):
                p.comparator(Path(tmp),"lora")
        import numpy as np
        with self.assertRaisesRegex(ValueError,"waveform split"):
            p.fit(None,"lora",{"clean":torch.zeros(12,2)},np.arange(12),None,(None,None),4)
