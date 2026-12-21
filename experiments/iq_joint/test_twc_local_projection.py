import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_local_projection as q
import twc_local_projection_run as run
from sfx5_mobile import size


class TestLocalProjection(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(936)

    def test_oracle_only_uses_matching_window(self):
        x = torch.randn(3,8,32,7,dtype=torch.complex64)
        coeff = torch.randn(3,8,7,1,dtype=torch.complex64)
        target = (x@coeff).flatten(1)
        result = q.projection(x,target)
        self.assertLess((target-result).norm(),.03*target.norm())
        other = target.clone()
        other[:,32:] *= 9.
        torch.testing.assert_close(result[:,:32],q.projection(x,other)[:,:32])
        silent = q.projection(0*x,target)
        self.assertTrue(torch.equal(silent,torch.zeros_like(target)))
        single = x[:,:,:,:1]
        orthogonal = (1j*single).flatten(1)
        self.assertLess(q.projection(single,orthogonal,True).abs().max(),1.e-5)

    @torch.no_grad()
    def test_identity_start_and_local_updates(self):
        for k in ("LRP0","LRP3","LRP6","LRP9"):
            for n in (256,8192):
                model = q.ProjectionStudent(k,n).eval()
                model.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
                model.read.weight.normal_(std=.003)
                x = torch.randn(3,n,dtype=torch.complex64)
                parts,first,d,delta = model.refine(x,*model.observe(x))
                torch.testing.assert_close(parts[0],first)
                self.assertTrue(torch.equal(delta,0*delta))
                model.local_out.weight.normal_(std=.002)
                out = model(x)
                self.assertTrue(torch.isfinite(out).all())
                self.assertGreater((out-first).norm(),0)
                torch.testing.assert_close(out[:1],model(x[:1]),rtol=.001,atol=.001)

    def test_gradient_and_teacher_boundary(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        for k in ("LRP0","LRP1","LRP4","LRP8","LRP11"):
            net = q.ProjectionStudent(k,256).eval()
            net.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
            a,b = q.groups(net)
            with torch.no_grad():
                net.read.weight.normal_(std=.003)
            z,logit = net.observe(x)
            batch = dict(y=x,initial=z,logit=logit,final=.81*x,observation=x,z=x,
                edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                teacher_feature=torch.randn(52,16),paired_iq=x)
            with patch.object(q.previous.prior.modes.mp.previous.b,"forward",side_effect=fake):
                value,log = q.accumulate(net,k,nn.Linear(64,128),batch,None,lambda z:z,"wisig",1.)
            self.assertTrue(value.isfinite())
            self.assertEqual(len(log)+1,len(q.NAMES))
            self.assertGreater(net.local_out.weight.grad.norm(),0)
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            self.assertTrue(all(p.grad is None for p in net.base.base.parameters()))
            lo = q.ProjectionStudent(k,8192)
            self.assertEqual([(s,t.shape) for s,t in net.named_parameters()],
                             [(s,t.shape) for s,t in lo.named_parameters()])
            for side,m in (("wisig",net),("lora",lo)):
                meta = dict(**run.signature(side,k),**size(m))
                run.validate(side,k,meta)
                self.assertLess(meta["real_scalars"],1000000)
                for bad in (dict(parent_key="FRQ9"),dict(target_reads=1),dict(f_updated=True),
                            dict(U_label_reads=1),dict(real_scalars=1000000)):
                    with self.assertRaises(ValueError):
                        run.validate(side,k,dict(meta,**bad))
        self.assertEqual(len(run.tasks()),76)
        from predict import modes
        for name,mode,args,deps,_ in run.tasks():
            if mode=="score" and args[-1]!="pairs":
                self.assertIn("predict-",deps[0])
                self.assertEqual(modes(args[-1]),["raw","restored"])
