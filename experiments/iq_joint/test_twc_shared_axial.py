import unittest
from unittest.mock import patch

import torch
from torch import nn

from sfx5_mobile import size
import twc_shared_axial as q
import twc_shared_axial_run as run


class SharedAxialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        torch.set_num_threads(2)

    def test_source_margin_and_pairing(self):
        scores = torch.tensor([[3.,0.],[0.,3.],[3.,0.],[0.,3.],[4.,0.],[4.,0.]])
        keep,pair = q.protection(scores+4,scores,scores)
        self.assertEqual((keep,pair),(0.,0.))
        bad = scores.clone()
        bad[2].neg_()
        keep,pair = q.protection(bad,scores,scores)
        self.assertGreater(keep,0.)
        self.assertGreater(pair,0.)
        keep,_ = q.protection(bad,torch.zeros_like(scores),scores)
        self.assertEqual(keep,0.)
        ix,pack = next(run.prev.bank.batches(torch.Generator().manual_seed(11)))
        for offset in (0,1):
            rows = ix[offset::2]
            torch.testing.assert_close(rows[:12]+1800,rows[12:24])
            torch.testing.assert_close(pack[offset::2][:12],pack[offset::2][12:24])
            self.assertTrue((rows[-2:]>=3600).all())

    def test_tied_repeat_and_shape(self):
        for key in ("RAX0","RAX5","RAX8","RAX11"):
            sig = None
            for side,n in (("wisig",256),("lora",8192)):
                model = q.SharedAxial(key,n).eval()
                current = [(k,p.shape) for k,p in model.named_parameters()]
                self.assertEqual(current,sig or current)
                sig = current
                meta = dict(**run.signature(side,key),**size(model))
                run.validate(side,key,meta)
                for bad in (dict(parent_key="TSD0"),dict(target_reads=1),dict(U_label_reads=1),
                            dict(f_updated=True),dict(parameters=1),dict(side="wrong")):
                    with self.assertRaises(ValueError):
                        run.validate(side,key,dict(meta,**bad))
                self.assertEqual(len(model.layers.axes),2)
                self.assertLess(meta["real_scalars"],1000000)
                calls = []
                model.layers.axes[0].register_forward_hook(lambda *args: calls.append(1))
                with torch.no_grad():
                    model.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
                    model.read.weight.normal_(std=.005)
                    x = torch.randn(2,n,dtype=torch.complex64)
                    y = model(x)
                    self.assertEqual(len(calls),2*q.CONFIG[key][2])
                    other = q.SharedAxial(key,n).eval()
                    other.load_state_dict(model.state_dict(),strict=True)
                    torch.testing.assert_close(other(x[:1]),y[:1],atol=.001,rtol=.001)
        tasks = run.tasks()
        self.assertEqual((len(tasks),len({v[0] for v in tasks})),(76,76))
        self.assertTrue(all(f.is_relative_to(run.ROOT) for row in tasks for f in row[-1]))

    def test_gradient_path(self):
        def fake(reader,z,side):
            return z.real[:,:8],z.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        for key,step in (("RAX0",.1),("RAX4",.5),("RAX8",.7),("RAX11",1.)):
            model = q.SharedAxial(key,256)
            model.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
            a,b = q.groups(model)
            batch = dict(y=x,initial=x*.9,logit=torch.randn(52,2),final=.81*x,observation=.92*x,z=x,
                         edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                         clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                         teacher_feature=torch.randn(52,16))
            with patch.object(q.timing.freq.prior.modes.mp.previous.b,"forward",side_effect=fake) as reader:
                value,log = q.accumulate(model,key,nn.Linear(64,128),batch,None,lambda z:z,"wisig",step)
            self.assertEqual(reader.call_count,2)
            self.assertTrue(value.isfinite())
            self.assertEqual(len(log)+1,len(q.NAMES))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            self.assertTrue(all(p.grad is None for p in model.base.path.parameters()))
