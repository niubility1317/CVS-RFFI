import copy
import unittest
import torch
from torch.nn.utils import parametrize
import dcr4_tied as d
import dcr4_tied_run as run


class TestTied(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(277)

    def test_independent_folds_and_odd_packing(self):
        w = torch.randn(5,3,83)
        for k in ("TWC2","TWC4","TWC7","TWC15"):
            plan = d.PLANS[k]
            def compress(x):
                block = d.Lookup(x,5,plan,True)
                centers = block.right_inverse(x).requires_grad_()
                out = block(centers)
                out.sum().backward()
                self.assertEqual(out.shape,x.shape)
                self.assertEqual(int(centers.grad.sum()),int(out.count_nonzero()))
                if plan[1]:
                    self.assertGreaterEqual(int((out==0).sum()),5*(249*plan[1]//1000))
                return out
            before = compress(w)
            after = w.clone()
            after[0] *= 4
            torch.testing.assert_close(compress(after)[1:],before[1:])

    def test_real_export_and_warm_cache(self):
        model = d.ancestor("RCA5",256)
        key = "TWC9"
        expected = run.stats(model)
        net = d.tie(copy.deepcopy(model),key,True)
        q = d.accounting(net)
        self.assertEqual(expected["parameters"],q["expanded_parameters"])
        self.assertLess(run.stats(net)["state_bytes"],expected["state_bytes"])
        self.assertEqual(run.stats(net)["parameters"],q["unshared_parameters"]+q["shared_centroids"])
        self.assertLess(run.stats(net)["parameters"],1000000)
        self.assertGreater(q["learned_index_count"],10000000)
        fresh = d.build(key,"RCA5",256)
        fresh.load_state_dict(net.state_dict(),strict=True)
        self.assertEqual(q,d.accounting(fresh))
        other = d.build(key,"RCA5",8192)
        self.assertEqual([(n,p.shape) for n,p in other.named_parameters()],
                         [(n,p.shape) for n,p in net.named_parameters()])
        y = torch.randn(2,256,dtype=torch.complex64)
        with torch.no_grad():
            raw = fresh(y)
            with parametrize.cached():
                torch.testing.assert_close(raw,net(y))
                torch.testing.assert_close(raw[:1],net(y[:1]),rtol=.001,atol=.001)

    def test_provenance_and_freeze(self):
        from predict import modes
        for parent in ("ECA3","RCA13"):
            jobs = run.tasks(parent)
            self.assertEqual(len(jobs),68)
            done = set()
            for name,mode,args,deps,files in jobs:
                self.assertTrue(set(deps)<=done)
                done.add(name)
                if mode=="score" and args[-1]!="pairs":
                    self.assertEqual(modes(args[-1]),["raw","restored"])
                    self.assertIn("predict-",deps[0])
            meta = run.signature("lora","TWC0",parent)
            for change in (dict(side="wisig"),dict(parent_key="other"),dict(plan=[]),
                           dict(target_reads=1),dict(U_label_reads=1),dict(parent="old")):
                with self.assertRaises(ValueError):
                    run.validate("lora","TWC0",parent,dict(meta,**change))
        with self.assertRaises(ValueError):
            run.tasks("WCA3")
