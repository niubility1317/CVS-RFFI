import unittest
from unittest.mock import patch

import torch
from torch import nn

from sfx5_mobile import size
import twc_timing as q
import twc_timing_run as run


class TestTiming(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1705)

    def test_own_observations(self):
        logits = torch.randn(2,2)
        z = torch.randn(2,256,dtype=torch.complex64)
        ref = {"initial":z+2.,"logit":logits-3.}
        a,b = q.teaching_inputs(ref,z,logits,.1)
        torch.testing.assert_close(a,ref["initial"])
        torch.testing.assert_close(b,ref["logit"])
        a,b = q.teaching_inputs(ref,z,logits,.175)
        torch.testing.assert_close(a,z+1)
        torch.testing.assert_close(b,logits-1.5)
        for step in (.25,1.):
            a,b = q.teaching_inputs({},z,logits,step)
            self.assertIs(a,z)
            self.assertIs(b,logits)

    def test_warmup_and_joint_updates(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        for k,phase in (("TSD0",.03),("TSD4",.18),("TSD8",.55),("TSD11",1.)):
            net = q.TimingStudent(k,256).eval()
            net.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
            a,b = q.groups(net)
            batch = dict(y=x,initial=x*.9,logit=torch.randn(len(x),2),final=.81*x,observation=.92*x,z=x,
                 edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                 clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                 teacher_feature=torch.randn(52,16))
            with patch.object(q.freq.prior.modes.mp.previous.b,"forward",side_effect=fake):
                value,log = q.accumulate(net,k,nn.Linear(64,128),batch,None,lambda z:z,"wisig",phase)
            self.assertTrue(value.isfinite())
            self.assertEqual(len(log)+1,len(q.NAMES))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            native = net.base.base
            for layer in (native.shift[-1],native.correct,native.align[0]):
                self.assertGreater(layer.weight.grad.norm(),0)
            self.assertTrue(all(p.grad is None for p in native.gain.parameters()))

    @torch.no_grad()
    def test_structure_and_replay(self):
        for k in ("TSD0","TSD5","TSD6","TSD11"):
            tree = None
            for n,side in ((256,"wisig"),(8192,"lora")):
                net = q.TimingStudent(k,n).eval()
                sig = [(name,p.shape) for name,p in net.named_parameters()]
                self.assertEqual(sig,tree or sig)
                tree = sig
                meta = dict(**run.signature(side,k),**size(net))
                run.validate(side,k,meta)
                self.assertLess(meta["real_scalars"],1000000)
                for bad in (dict(parent_key="FRQ9"),dict(U_label_reads=1),dict(f_updated=True),
                            dict(target_reads=1),dict(real_scalars=1000000)):
                    with self.assertRaises(ValueError):
                        run.validate(side,k,dict(meta,**bad))
                net.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
                net.read.weight.normal_(std=.002)
                net.base.base.correct.weight.normal_(std=.002)
                x = torch.randn(3,n,dtype=torch.complex64)
                y = net(x)
                self.assertTrue(torch.isfinite(y).all())
                torch.testing.assert_close(y[:1],net(x[:1]),rtol=.001,atol=.001)
        self.assertEqual(len(run.tasks()),76)
