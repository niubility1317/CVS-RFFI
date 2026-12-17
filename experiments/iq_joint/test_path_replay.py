import unittest
from unittest.mock import patch
import torch
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from path_replay_data import replay,undo_alignment
from path_replay import PathEditor,objectives,ARMS
from path_replay_run import metadata,run,schedule
from band_space_data import alignment
from export_shared import PathSolve


class Physics(unittest.TestCase):
    def test_samplewise_replay(self):
        for side,n in b.N.items():
            x=torch.randn(2,n,dtype=torch.complex64,requires_grad=True)
            h=torch.randn(2,4,n,dtype=x.dtype)
            st=torch.randint(3,(2,n))
            fir=torch.zeros(9,1,49)
            fir[0,0,24]=1
            fir[4,0,24]=1
            fir[8,0,24]=1
            z=replay(x,side,fir,h,st)
            delayed=x if side=="lora" else torch.cat((x[:,1:25].flip(1),x[:,:-24]),1)
            ref=h.gather(1,st[:,None]).squeeze(1)*delayed
            torch.testing.assert_close(z,ref+h[:,3]*ref.conj())
            z.abs().mean().backward()
            self.assertTrue(x.grad.isfinite().all())
            s=.83*x.detach()*torch.exp(.0004j*torch.arange(n))
            torch.testing.assert_close(alignment(side,s,x)*undo_alignment(side,s,x),x)

    def test_pair_and_replay_counts(self):
        info=torch.tensor([[i,0,k,k%6] for k in range(25) for i in range(6)])
        for idx in (7,14,15):
            ids=schedule(info,idx)
            self.assertTrue(torch.equal(info[ids,0],info[:,0]))
            self.assertTrue(torch.equal(info[ids[:36]],info[:36]))
            self.assertTrue(torch.equal(info[ids[108:]],info[108:]))
            expected={7:36,14:0,15:72}[idx]
            self.assertEqual(int(((info[ids,2]>=12)&(info[ids,2]<18)).sum()),expected)

    def test_physics_gradient_and_deployment(self):
        y=torch.randn(24,256,dtype=torch.complex64)
        x=torch.randn_like(y)
        base=.9*y
        fir=torch.zeros(9,1,49)
        fir[0,0,-1]=1
        h=torch.ones(24,4,256,dtype=y.dtype)
        h[:,3]=0
        truth=(x,x,h,torch.zeros_like(y.real,dtype=torch.long),fir,torch.zeros(24,1,dtype=torch.bool))
        m=PathEditor("HX7").eval()
        v=m(y,base)
        torch.testing.assert_close(v[0],base,rtol=0,atol=0)
        terms=[objectives(j,"wisig",v,y,base,x,truth)[0] for j in range(8)]
        torch.testing.assert_close(terms[7]-terms[0],sum(terms[j]-terms[0] for j in (1,2,4)))
        terms[7].backward()
        for layer in (m.noise,m.channel,m.edit):
            self.assertTrue(layer.weight.grad.isfinite().all() and layer.weight.grad.norm()>0)
        with torch.no_grad():
            m.edit.weight.normal_(std=.01)
            for n in b.N.values():
                waves=torch.randn(2,4,n,dtype=y.dtype)
                params=torch.zeros(1,2)
                traced=torch.jit.trace(PathSolve(m),(waves[:1],params),check_trace=False)
                expected=m(waves[:,0],waves[:,3])[0]
                torch.testing.assert_close(traced(waves[1:],params),expected[1:],rtol=2.e-5,atol=1.e-5)

    def test_frozen_source(self):
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in b.SIDES:
                cfg=metadata(side,k)
                self.assertFalse(cfg["target_reads"] or cfg["f_updated"] or cfg["U_label_reads"])
                self.assertIn("/"+side+"/TC1/",cfg["parent"])
                self.assertEqual(cfg["steps"],{ "HX18":800,"HX19":4800}.get(k,2400))
        with patch.object(b,"read",return_value=metadata("wisig","HX7")):
            for side,key in (("lora","HX7"),("wisig","HX3")):
                with self.assertRaises(ValueError):
                    run("predict",side,key)
        with self.assertRaises(ValueError):
            run("score","lora","HX7")
