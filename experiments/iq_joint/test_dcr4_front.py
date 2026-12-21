import copy
import unittest

import torch
import dcr4_front as d
import dcr4_front_run as r
from predict import modes


class FrontTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(76)
        cls.teacher = d.base.build("DGD0","DCR4",256)

    def test_shapes_counts_and_replay(self):
        y = torch.randn(4,256,dtype=torch.complex64)
        for phase,first,model in (("tc","DCR4",self.teacher),("edit","TCA7",d.build("TCA7","DCR4",256))):
            grams,x,z = d.collect(model,y,phase=="tc")
            for k in r.KEYS[phase]:
                child = d.thin(copy.deepcopy(model),k,grams)
                self.assertEqual(r.counts(k,first),r.stats(child)["parameters"])
                if k not in ("TCA3","TCA15","ECA15"):
                    continue
                ref = d.build(k,first,256)
                ref.load_state_dict(child.state_dict(),strict=True)
                torch.testing.assert_close(ref(y),child(y))
                if phase=="tc":
                    d.project(child,d.modal_inputs(child,y),z)
                if d.spec(k)[-1]:
                    d.editable(child,k).requires_grad_(True)
                    d.objective(child,model,k,x,z).backward()
                    self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                        for p in d.editable(child,k).parameters()))
                    self.assertFalse(any(p.grad is not None for p in model.parameters()))
                if k in ("ECA15","TCA15"):
                    other = d.build(k,first,8192)
                    self.assertEqual([(n,p.shape) for n,p in child.named_parameters()],
                                     [(n,p.shape) for n,p in other.named_parameters()])

    def test_negative_and_schedule(self):
        for phase,parent in (("tc","DCR4"),("edit","DCR4"),("edit","TCA2")):
            jobs = r.tasks(phase,parent)
            self.assertEqual(len(jobs),68)
            done = set()
            for name,mode,args,deps,files in jobs:
                self.assertTrue(set(deps)<=done)
                self.assertTrue(all(r.ROOTS[phase] in p.parents for p in files))
                if mode=="score" and args[-1]!="pairs":
                    self.assertEqual(modes(args[-1]),["raw","restored"])
                    self.assertIn("predict-",deps[0])
                done.add(name)
            k = r.KEYS[phase][0]
            good = dict(**r.signature(phase,"wisig",k,parent),parameters=r.counts(k,parent))
            r.validate(phase,"wisig",k,parent,good)
            for v in (dict(parent_key="SFX5"),dict(side="lora"),dict(U_label_reads=1),dict(target_reads=1)):
                with self.assertRaises(ValueError):
                    r.validate(phase,"wisig",k,parent,dict(good,**v))
        for phase,parent in (("tc","TCA0"),("edit","ECA0"),("tc","SFX5")):
            with self.assertRaises(ValueError):
                r.allowed(phase,parent)
