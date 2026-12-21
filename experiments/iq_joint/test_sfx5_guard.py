import copy
import unittest

import torch
from predict import modes
import sfx5_guard as g
import sfx5_guard_run as r


class GuardTest(unittest.TestCase):
    def test_threshold_and_joint_selection(self):
        a = {"wisig":159261,"lora":28422}
        for s,limit in (("wisig",15),("lora",2)):
            self.assertTrue(r.eligible(a[s]-limit,a[s]))
            self.assertFalse(r.eligible(a[s]-limit-1,a[s]))
        data = {"wisig":{"DCP2":159270,"DCP4":159280,"DCP8":159100},
                "lora":{"DCP2":28422,"DCP4":28419,"DCP8":28429}}
        self.assertEqual(r.select(data,list(data["wisig"]),a),"DCP2")

    def test_source_folds(self):
        rx = r.source_rx()
        self.assertEqual(rx.numel(),3900)
        self.assertTrue(torch.equal(rx[:1800],rx[1800:3600]))
        self.assertTrue(torch.equal(rx[:1800],rx[3600:].repeat_interleave(6)))
        self.assertEqual(rx.bincount().tolist(),[780]*5)
        x = torch.randn(5,50,10)
        group = torch.arange(50)%5
        gram = g.moments(x,group)
        x[2,group==2] += 5
        torch.testing.assert_close(gram[2],g.moments(x,group)[2])

    def test_graph_and_ancestry(self):
        jobs = r.tasks()
        ready = set()
        for _ in jobs:
            ready.update(name for name,_,_,deps,_ in jobs if set(deps)<=ready)
        self.assertEqual(len(ready),50)
        for key in g.KEYS:
            self.assertEqual(modes(key),["raw","restored"])
            meta = dict(**r.signature("wisig",key),parameters=r.COUNTS[g.KEYS.index(key)])
            r.validate("wisig",key,meta)
            for name,val in (("side","lora"),("steps",-1),("parent","other"),
                             ("U_label_reads",1),("target_reads",1),("f_updated",True)):
                with self.assertRaises(ValueError):
                    r.validate("wisig",key,dict(meta,**{name:val}))
        for name,stage,(_,side,key),deps,paths in jobs:
            if stage=="score" and key!="pairs":
                i = next(i for i,keys in enumerate(g.GROUPS) if key in keys)
                self.assertEqual(deps,[side+"-predict-"+str(i)])

    def test_equivalence_and_training(self):
        net = g.build("SFX5",256)
        y = torch.randn(10,256,dtype=torch.complex64)
        common = net.base.common(y)
        _,_,x,_,ref = net.base.design(common)
        rx = torch.arange(len(y))%5
        gram = g.calibration(net.base,x,ref,rx)
        teacher = net.base.head(x,ref)
        expected = net(y)
        for k in ("DCP0","DCP1","DCP11"):
            a = g.compress(copy.deepcopy(net),k,gram)
            b = g.skeleton(k,256)
            b.load_state_dict(a.state_dict(),strict=True)
            self.assertEqual(r.stats(b)["parameters"],r.COUNTS[g.KEYS.index(k)])
            torch.testing.assert_close(b(y),g.finish(b,common,y))
            if k!="DCP11":
                torch.testing.assert_close(b(y),expected)
        loss = g.objective(b.base.head.requires_grad_(True)(x,ref),teacher,rx)
        loss.backward()
        self.assertTrue(g.clip_folds(b.base.head).isfinite().all())
        self.assertTrue(all(t.grad is None for t in net.parameters()))

    def test_same_native_structure(self):
        def config(n):
            model = g.skeleton("DCP11",n)
            return [(name,p.shape) for name,p in model.named_parameters()]
        self.assertEqual(config(256),config(8192))
