import copy
import unittest
import torch
import dcr4_rank as d
import dcr4_rank_run as run


class TestRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(550)

    def test_fold_exclusion_and_full_rank_replay(self):
        net = d.ancestor("ECA3",256)
        x = torch.randn(300,2048)
        rx = torch.arange(len(x))%5
        fit = d.regress(net.base,x,rx)
        changed = x.clone()
        changed[rx==2] += 10.
        for a,b in zip(fit,d.regress(net.base,changed,rx),strict=True):
            torch.testing.assert_close(a[2],b[2])
        with self.assertRaises(ValueError):
            d.regress(net.base,x,rx.clamp_max(3))
        copy_base = copy.deepcopy(net.base)
        proj = d.project(copy_base,120,fit)
        for original,dual in zip(d.layers(net.base),d.layers(copy_base),strict=True):
            extra = torch.randn(12,original[0].weight.size(1)-2048)
            def call(c,iq):
                return c[0](torch.cat((iq,extra),1)[None].expand(5,-1,-1))
            torch.testing.assert_close(call(original,x[:12]),call(dual,proj(x[:12])),
                                       rtol=.0001,atol=.00002)

    def test_physical_pruning(self):
        net = d.ancestor("WCA15",256)
        y = torch.randn(4,256,dtype=torch.complex64)
        fit = d.regress(net.base,torch.randn(200,2048),torch.arange(200)%5)
        z = d.directions.prefix(net,y)
        for k in ("RCA0","RCA7","RCA9","RCA12","RCA13","RCA14","RCA15"):
            model = d.Recovery(copy.deepcopy(net),k,fit)
            other = d.build(k,"WCA15",8192)
            self.assertEqual([(n,p.shape) for n,p in model.named_parameters()],
                             [(n,p.shape) for n,p in other.named_parameters()])
            restored = d.build(k,"WCA15",256)
            restored.load_state_dict(model.state_dict(),strict=True)
            torch.testing.assert_close(restored(y),model.finish(z,y))
            self.assertTrue(torch.isfinite(restored(y)).all())

    def test_provenance_and_freeze(self):
        from predict import modes
        for parent in ("ECA3","WCA4"):
            jobs = run.tasks(parent)
            self.assertEqual(len(jobs),68)
            done = set()
            for name,mode,args,deps,files in jobs:
                self.assertTrue(set(deps)<=done)
                done.add(name)
                if mode=="score" and args[-1]!="pairs":
                    self.assertEqual(modes(args[-1]),["raw","restored"])
                    self.assertIn("predict-",deps[0])
            meta = run.signature("lora","RCA0",parent)
            for change in (dict(side="wisig"),dict(parent_key="other"),dict(plan=[]),
                           dict(target_reads=1),dict(U_label_reads=1),dict(parent="stale")):
                with self.assertRaises(ValueError):
                    run.validate("lora","RCA0",parent,dict(meta,**change))
        with self.assertRaises(ValueError):
            run.tasks("QKD4")
