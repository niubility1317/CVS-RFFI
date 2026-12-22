import unittest
from unittest.mock import patch
import torch
import btl1_adaptive_run as r
from sfx5_mobile import rms,phase_fit


class GainTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(365)

    @torch.no_grad()
    def test_statistics_against_explicit_fit(self):
        q = r.q
        class Stub:
            def parameters(self):
                return iter([torch.zeros(1)])
        # Independent explicit real-valued design matrix including cross terms.
        b,n = 104,24
        out = torch.randn(b,n,dtype=torch.complex64)
        v = torch.randn(b,4,n,dtype=out.dtype)*.3
        x = torch.randn(b,q.FEATURES)
        target = out+v[:,0]*.08+v[:,1]*(x[:,1:2]*.15)
        scaled = v/rms(out)[:,None]
        gram = torch.bmm(scaled,scaled.conj().transpose(1,2)).real/n
        with patch.object(q,"packet",return_value=(out,v,x,gram)):
            sol,count = q.fit(Stub(),[(out,target)])
        f = torch.nn.functional.pad(x,(0,1),value=1.)
        design = torch.view_as_real(scaled).flatten(2).transpose(1,2)
        a = (design[:,:,:,None]*f[:,None,None,:]).reshape(b*n*2,-1).double()
        y = torch.view_as_real((phase_fit(target,out)-out)/rms(out)).flatten().double()
        left = a.T@a/n
        rhs = a.T@y/n
        weights = torch.linalg.solve(left+.005*torch.diag(left.diag().clamp_min(b*1.e-8)),rhs)
        self.assertEqual(count,b)
        torch.testing.assert_close(sol.flatten(),weights.float(),atol=.00004,rtol=.0001)

    @torch.no_grad()
    def test_shapes_and_replay(self):
        q = r.q
        for group,n in ((1,256),(7,8192)):
            keys = q.group_keys(group)
            src = q.base.Student(q.CONFIG[keys[0]][0],n).eval()
            src.core.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
            src.core.read.weight.normal_(std=.03)
            x = torch.randn(4,n,dtype=torch.complex64)
            a,_ = q.fit(src,[(x,x*.92)])
            nets = {k:q.Adaptive(k,n).eval() for k in keys}
            for m in nets.values():
                m.core.load_state_dict(src.core.state_dict(),strict=True)
                m.adjust.weight.copy_(a[:,:-1])
                m.adjust.bias.copy_(a[:,-1])
                self.assertEqual(r.size(m)["parameters"],r.size(src)["parameters"]+304)
                self.assertLess(r.size(m)["real_scalars"],1000000)
            results = q.grouped(nets,x)
            for k,m in nets.items():
                torch.testing.assert_close(m(x[:1]),results[k][:1],atol=.001,rtol=.001)
            clone = q.Adaptive(k,n).eval()
            clone.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(clone(x),results[k])

    def test_contract(self):
        self.assertEqual(len(r.tasks()),132)
        meta = dict(r.prior.signature("wisig","BLR1"),parameters=467835,real_scalars=619995)
        path = r.prior.ROOT/"wisig"/"BLR1"
        obj = dict(meta,key="BAG0",parameters=468139,real_scalars=620299,recipe=list(r.q.CONFIG["BAG0"]),
                   calibration_count=62400,new_steps=0,frozen_fit=str(path/"final.pt"))
        with patch.object(r,"inherited",return_value=(path,meta)):
            r.validate("wisig","BAG0",obj)
            for bad in (dict(side="lora"),dict(target_reads=1),dict(f_updated=True),dict(U_label_reads=1),
                        dict(new_steps=2),dict(calibration_count=300),dict(parameters=467835),dict(recipe=[])):
                with self.assertRaises(ValueError):
                    r.validate("wisig","BAG0",dict(obj,**bad))
