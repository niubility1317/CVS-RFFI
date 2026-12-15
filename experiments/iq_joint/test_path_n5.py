import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import torch
import bindings as b
from path_n5_run import ARMS, PathN5, load_trace, Aligned, penalty, traces
from path_n5 import spectral_regret
from efficient_run import loss
from many import Many
from predict import modes


class PhysicsTests(unittest.TestCase):
    def test_trace_boundary(self):
        with tempfile.TemporaryDirectory() as d,patch.object(b,"RUNS",Path(d)):
            p=Path(d)/traces.RUN/"lora"
            p.mkdir(parents=True)
            b.save(p/"complete.json",dict(side="wisig",source="x",extension="wrong",seed=b.SEED,
                   extra_seed=1,block=64,fields=traces.FIELDS,observations=96,target_reads=1,U_label_reads=0))
            with self.assertRaises(ValueError):
                load_trace("lora",8)

    def test_slot_alignment_and_clean_identity(self):
        n,t=48,256
        base=np.ones((n,5,t),np.complex64)
        extra=np.ones((n,5,2,2,t),np.complex64)
        trace=np.ones((n,6,2,4,16),np.float32)
        for i in range(n):
            for k in (0,1):
                for slot in range(6):
                    code=100*(i+1)+10*slot+k
                    trace[i,slot,k,:,0]=code
                    if slot:
                        extra[i,slot-1,k,0]=code
                    else:
                        base[i,1+2*k]=code
        sample=Aligned(np.arange(n)^1,12,"wisig",True,extra=extra)
        sample.trace=trace
        with patch.object(torch.Tensor,"cuda",lambda v:v),patch.object(b,"tensor",torch.as_tensor):
            for _ in range(8):
                _,_,y,_,offset,labels=sample(base,sample.mates,12,None,48,"wisig")
                torch.testing.assert_close(y.real[:,0],labels[:,0,0])
                self.assertTrue((labels[offset==0,:,12]==0).all())
                self.assertTrue((labels[offset==0,:,11]==1).all())
        self.assertTrue((trace[...,0]>=100).all())

    def test_objectives_and_single_packet(self):
        torch.set_num_threads(2)
        class Reader(torch.nn.Module):
            def forward(self,v):
                h=v[:,:32].flatten(1)
                return h[:,:10],h
        x=torch.randn(2,256,dtype=torch.complex64).repeat_interleave(2,0)
        y=x+.15*torch.randn_like(x)
        ref=Reader()
        ground=torch.view_as_real(x)
        cache=(ground,*ref(ground))
        trace=torch.rand(4,4,16)
        self.assertEqual(spectral_regret(x,y,x).item(),0.)
        for key in ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            m=PathN5(key)
            if key=="Z0":
                original=Many("N5")
                original.load_state_dict(m.state_dict(),strict=True)
                torch.testing.assert_close(original(y),m(y))
            groups=m.optimizer_groups()
            self.assertCountEqual([id(p) for g in groups for p in g["params"]],[id(p) for p in m.parameters()])
            v,_=loss(m,key,ref,torch.view_as_real,x,y,x,torch.zeros(4,dtype=torch.long),"lora",cache,
                auxiliary=lambda state,z:penalty(key,state,z,y,x,trace))
            v.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
            if key=="Z4":
                self.assertGreater(m.path.estimate.weight.grad.abs().sum().item(),0.)
                self.assertGreater(m.path.filter[-1].weight.grad.abs().sum().item(),0.)
                with torch.no_grad():
                    m.path.filter[-1].weight.normal_(0,.01)
                    self.assertFalse(torch.equal(m(y),m(y,omit="path")))
            with torch.no_grad():
                torch.testing.assert_close(m(y[:1]),m(y)[:1],atol=2e-5,rtol=1e-4)
