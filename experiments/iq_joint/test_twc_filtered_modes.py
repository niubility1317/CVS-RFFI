import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_filtered_modes as q
import twc_filtered_modes_run as run
from sfx5_mobile import size


class TestFiltered(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(310)

    def test_local_residual_and_mask(self):
        x = torch.randn(3,256,dtype=torch.complex64)
        t = torch.linspace(-1.,1.,256)
        y = x*(1+.22j*t)
        valid = torch.ones_like(x.real)
        valid[:,-24:] = 0
        e = valid*(y-x)
        g = q.gain_change(y,e,valid,33)
        self.assertLess((valid*(y-(1+g)*x)).norm(),.2*e.norm())
        net = q.FilteredStudent("FMR9",256)
        net.frame.fit(torch.randn(64,256,dtype=x.dtype),torch.ones(64))
        def measure(signal):
            a,b,c,extra,d = net.channel(x,signal,valid)
            return a,b,c,*extra,d
        changed = y.clone()
        changed[:,-24:] += 100.
        for a,b in zip(measure(y),measure(changed),strict=True):
            torch.testing.assert_close(a,b)

    def test_accumulation_matches_full_gradient(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        k = "FMR11"
        net = q.FilteredStudent(k,256).eval()
        net.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
        a,b = q.groups(net)
        aux = nn.Linear(64,128)
        z,logit = net.observe(x)
        batch = dict(y=x,initial=z,logit=logit,final=.85*x,observation=x,z=x,
            edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
            clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
            teacher_feature=torch.randn(52,16),paired_iq=x)
        with patch.object(q.modes.mp.previous.b,"forward",side_effect=fake):
            args = (net,k,aux,batch,None,lambda z:z,"wisig",1.)
            loss,log = q.objective(*args)
            loss.backward()
            pars = a+b+list(aux.parameters())
            grads = [p.grad.clone() for p in pars]
            net.zero_grad(set_to_none=True)
            aux.zero_grad(set_to_none=True)
            total,merged = q.accumulate(*args)
            torch.testing.assert_close(loss,total,rtol=.0001,atol=.00001)
            torch.testing.assert_close(log,merged,rtol=.0001,atol=.00001)
            for p,g in zip(pars,grads,strict=True):
                torch.testing.assert_close(p.grad,g,rtol=.001,atol=.00001)
            self.assertEqual(len(merged)+1,len(q.NAMES))

    def test_geometry_and_parent(self):
        tree = None
        for k,n in (("FMR0",256),("FMR4",8192),("FMR7",256),("FMR10",8192)):
            net = q.FilteredStudent(k,n).eval()
            side = "wisig" if n==256 else "lora"
            meta = dict(**run.signature(side,k),**size(net))
            run.validate(side,k,meta)
            for bad in (dict(parent_key="CSM0"),dict(microbatches=1),dict(target_reads=1),
                        dict(U_label_reads=1),dict(f_updated=True),dict(real_scalars=1000000)):
                with self.assertRaises(ValueError):
                    run.validate(side,k,dict(meta,**bad))
            shapes = [(name,p.shape) for name,p in net.named_parameters()]
            self.assertEqual(shapes,tree or shapes)
            tree = shapes
            with torch.no_grad():
                net.read.weight.normal_(std=.003)
                x = torch.randn(2,n,dtype=torch.complex64)
                torch.testing.assert_close(net(x)[:1],net(x[:1]),atol=.001,rtol=.001)
