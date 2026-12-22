import unittest
from unittest.mock import patch

import torch
from torch import nn

import btl1_residual as q
import btl1_residual_run as run


class TestResidual(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(812)
        torch.set_num_threads(2)

    def test_contracts(self):
        rows = run.tasks()
        self.assertEqual(len(set(r[0] for r in rows)),116)
        for group in range(8):
            row = "lora-predict-G"+str(group)
            self.assertEqual([t[2][-1] for t in rows if t[3]==[row]],list(q.group_keys(group)))
        self.assertTrue(all(f.is_relative_to(run.ROOT) for t in rows for f in t[4]))
        for k in q.KEYS:
            meta = dict(run.signature("wisig",k),parameters=run.COUNTS[int(q.CONFIG[k][0])],real_scalars=940000)
            run.validate("wisig",k,meta)
            for err in (dict(parent_key="BTR1"),dict(parent_key="TWC3"),dict(target_reads=1),
                        dict(U_label_reads=1),dict(steps=2400),dict(real_scalars=1000000),
                        dict(side="lora"),dict(parent="other"),dict(f_updated=True)):
                with self.assertRaises(ValueError):
                    run.validate("wisig",k,dict(meta,**err))

    @torch.no_grad()
    def test_export(self):
        for k in q.KEYS[::12]:
            signature = None
            for side,n in (("wisig",256),("lora",8192)):
                net = q.Student(k,n).eval()
                manifest = [(key,t.shape) for key,t in net.named_parameters()]
                self.assertEqual(manifest,signature or manifest)
                signature = manifest
                run.validate(side,k,dict(run.signature(side,k),**run.size(net)))
                self.assertFalse(any(p.endswith(".codes") for p in net.state_dict()))
                net.core.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
                net.core.read.weight.normal_(std=.005)
                x = torch.randn(2,n,dtype=torch.complex64)
                y = net(x)
                clone = q.Student(k,n).eval()
                clone.load_state_dict(net.state_dict(),strict=True)
                variants = {v:q.Student(v,n).eval() for v in q.group_keys(q.KEYS.index(k)//3)}
                for m in variants.values():
                    m.load_state_dict(net.state_dict(),strict=True)
                outs = q.grouped(variants,x)
                for v,m in variants.items():
                    torch.testing.assert_close(outs[v],m(x))
                self.assertEqual(y.shape,x.shape)
                torch.testing.assert_close(y[:1],clone(x[:1]),atol=.001,rtol=.001)

    def test_paired_gradients(self):
        def fake(reader,z,side):
            return z.real[:,:8],z.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        for k,progress in (("BLR1",.1),("BLR4",.3),("BLR19",.6),("BLR22",1.)):
            net = q.Student(k,256)
            net.core.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
            a,b = q.groups(net)
            batch = dict(y=x,initial=x*.9,logit=torch.randn(52,2),final=.81*x,observation=.92*x,
                         anchor=x,tc=x,changes=torch.randn(52,2,256,dtype=x.dtype)*.01,cp=.01*x,cycle_logits=torch.randn(52,3),before=.85*x,
                         features=torch.randn(52,16,128),clean_scores=torch.randn(52,8),
                         teacher_scores=torch.randn(52,8),teacher_feature=torch.randn(52,16))
            with patch.object(q.b,"forward",side_effect=fake) as reader:
                value,log = q.accumulate(net,k,nn.Linear(64,128),batch,None,lambda z:z,"wisig",progress)
            self.assertEqual(reader.call_count,2)
            self.assertTrue(value.isfinite())
            self.assertEqual(len(log)+1,len(q.NAMES))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            self.assertTrue(all(p.grad is None for p in net.parameters() if not p.requires_grad))
