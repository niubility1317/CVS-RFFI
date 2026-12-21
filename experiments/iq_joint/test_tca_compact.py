import copy
import unittest
import torch

import tca_compact_run as r
import tca_compact as q
from predict import modes


class TinyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(620)
        torch.set_num_threads(2)

    def test_gradients_and_size(self):
        source = q.Observer("OMD2")
        teacher = r.prev.d.base.build("DGD0","DCR4",256)
        original = r.features.core(teacher).tc.prior.base
        source = q.student(original)
        info = r.features.size(source)
        self.assertEqual(info["parameters"],853329)
        self.assertLess(info["real_scalars"],1000000)
        x = torch.randn(52,256,dtype=torch.complex64)
        with torch.no_grad():
            signals = r.features.targets(teacher,x)
            signals.update(y=x,teacher_feature=torch.randn(52,32),
                           clean_scores=torch.randn(52,6),teacher_scores=torch.randn(52,6))
        class Reader(torch.nn.Module):
            def features(self,x):
                return x.real[:,:32]
            def classify_features(self,x):
                return x[:,:6]
        for code in ("QKD0","QKD7","QKD11"):
            net = copy.deepcopy(source)
            first,late,aux = q.parameters(net,code)
            self.assertEqual(len(set(first+late)),len(first+late))
            total,log = q.loss(net,code,aux,signals,Reader(),lambda y:y,"wisig",original.context.kernel)
            self.assertEqual(len(log)+1,len(q.NAMES))
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(first+late,1,error_if_nonfinite=True)
            self.assertGreater(norm,0)
            self.assertFalse(any(p.grad is not None for p in original.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(net(x[:1]),net(x[:4])[:1],atol=.001,rtol=.001)
        net = q.student()
        net.load_state_dict(source.state_dict(),strict=True)
        with torch.no_grad():
            self.assertTrue(torch.isfinite(net(torch.randn(2,8192,dtype=torch.complex64))).all())

    def test_schedule_and_negative(self):
        done = set()
        for name,mode,args,deps,files in r.tasks():
            self.assertTrue(set(deps)<=done)
            done.add(name)
            if mode=="score" and args[-1]!="pairs":
                self.assertEqual(modes(args[-1]),["raw","restored"])
                self.assertEqual(deps,[args[1]+"-predict-"+args[-1]])
        self.assertEqual(len(done),92)
        meta = dict(**r.signature("wisig","QKD1"),**r.features.size(q.student()))
        r.validate("wisig","QKD1",meta)
        for change in (dict(side="lora"),dict(U_label_reads=1),dict(target_reads=1),
                       dict(parent_key="SFX5"),dict(steps=1),dict(parameters=1000000)):
            with self.assertRaises(ValueError):
                r.validate("wisig","QKD1",dict(meta,**change))
