import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_periodic as q
import twc_periodic_run as r


class TestPeriodic(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(742)

    def test_geometry_including_buffers(self):
        x = torch.randn(52,256,dtype=torch.complex64)
        for n in (256,8192):
            waves = torch.randn(2,n,dtype=torch.complex64)
            torch.testing.assert_close(q.spectrum(q.spectrum(waves),True),waves)
            same = q.consensus(waves)
            torch.testing.assert_close(q.consensus(same),same)
            torch.testing.assert_close(q.consensus(waves[:1]),same[:1])
        ref = None
        for k in q.KEYS:
            m = q.PeriodicStudent(k).eval()
            tree = [(key,t.shape) for key,t in m.state_dict().items()]
            self.assertEqual(tree,ref or tree)
            ref = tree
            self.assertFalse(any(key.endswith(".codes") for key,_ in tree))
            self.assertLess(r.features.size(m)["real_scalars"],1000000)
            with torch.no_grad():
                z,p = m.observe(x[:2])
                torch.testing.assert_close(m(x[:1]),m.details(x[:2],z,p)[0][:1],atol=.001,rtol=.001)
                self.assertEqual(m(waves[:1]).shape,(1,8192))

    def test_objective(self):
        x = torch.randn(52,256,dtype=torch.complex64)
        def fake(ref,out,side):
            return out.real[:,:8],out.imag[:,:16]
        for k in ("PWC0","PWC5","PWC7","PWC11"):
            m = q.PeriodicStudent(k).eval()
            a,b = q.groups(m)
            initial,logit = m.observe(x)
            batch = dict(y=x,initial=initial,logit=logit,final=x*.95,observation=x,z=x,
                         edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                         clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                         teacher_feature=torch.randn(52,16))
            with patch.object(q.b,"forward",side_effect=fake):
                loss,metrics = q.objective(m,k,nn.Linear(64,128),batch,None,lambda x:x,"wisig",1.)
            self.assertEqual(metrics.numel()+1,len(q.NAMES))
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            self.assertTrue(all(p.grad is None for p in m.base.base.parameters()))

    def test_source_and_schedule(self):
        from predict import modes
        tasks = r.tasks()
        self.assertEqual(len(tasks),108)
        done = set()
        for name,mode,args,deps,files in tasks:
            self.assertTrue(set(deps)<=done)
            done.add(name)
            if mode=="fit" and args[-1] in q.KEYS:
                self.assertEqual(len(deps),16)
            if mode=="score" and args[-1]!="pairs":
                self.assertEqual(modes(args[-1]),["raw","restored"])
                self.assertIn("predict-",deps[0])
        info = dict(**r.signature("lora","PWC9"),**r.features.size(q.PeriodicStudent("PWC9")))
        r.validate("lora","PWC9",info)
        for change in (dict(side="wisig"),dict(parent_key="QKD4"),dict(parent="other"),
                       dict(target_reads=1),dict(U_label_reads=1),dict(real_scalars=1000001)):
            with self.assertRaises(ValueError):
                r.validate("lora","PWC9",dict(info,**change))
