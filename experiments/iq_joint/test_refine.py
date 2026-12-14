import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
import bindings as b
from refinement import Refined, apply, transpose, ARMS
from refine_run import loss_step, parent


class RefinementTests(unittest.TestCase):
    def test_incompatible_uplink(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b,"RUNS",Path(tmp)), \
                patch.object(b,"source_parent",return_value=Path(tmp)/"lora"):
            import measurement
            src=Path(tmp)/measurement.RUN/"lora"/"S3"
            src.mkdir(parents=True)
            b.save(src/"frozen.json",dict(side="wisig",stage="S3",steps=6000,
                seed=measurement.SEED,source=str(b.PARENT/"wisig"),target_reads=0,
                U_label_reads=0,initialization="scratch",teacher=True,reader_seed=2026092701))
            with self.assertRaises(ValueError):
                parent("lora")

    def test_transpose(self):
        x,q=torch.randn(2,3,256,dtype=torch.complex128)
        h=torch.randn(3,7,256,dtype=x.dtype)
        torch.testing.assert_close((apply(x,h).conj()*q).sum(),(x.conj()*transpose(q,h)).sum())

    def test_four_arms(self):
        torch.set_num_threads(2)
        device="cuda" if torch.cuda.is_available() else "cpu"
        class Reader(nn.Module):
            def forward(self,v):
                h=v[:,:10].flatten(1)
                return h[:,:10],h
        for n in (256,8192):
            x=torch.randn(4,n,dtype=torch.complex64,device=device)
            y=x+.1*torch.randn_like(x)
            for arm in ARMS:
                net=Refined(arm).to(device)
                offset=torch.tensor([0,1,0,1],device=device)
                val,_=loss_step(net,arm,Reader(),torch.view_as_real,x,y,x,offset,"lora")
                val.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                if net.refine:
                    with torch.no_grad():
                        self.assertGreater(net.operator[-1].weight.grad.abs().max().item(),0.)
                        torch.testing.assert_close(net(y,omit="inverse"),net.base(y))
                        torch.testing.assert_close(net(y)[:1],net(y[:1]),atol=2e-5,rtol=2e-4)


if __name__=="__main__":
    unittest.main()
