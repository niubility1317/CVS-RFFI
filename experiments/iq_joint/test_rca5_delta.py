import copy
import unittest

import torch
from torch import nn

import rca5_delta as d
import rca5_delta_run as run


class TestDelta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1702)

    @torch.no_grad()
    def test_center_and_full_rank(self):
        for make,x in [(lambda:nn.Linear(11,8),torch.randn(80,11)+2),
                       (lambda:nn.Conv2d(11,8,1),torch.randn(3,11,4,5)-1)]:
            layer,ref = make(),make()
            hook = d.Moments(d.difference(layer,ref))
            hook(layer,(x,))
            fit = hook.finish()
            small = d.Delta(layer,ref,3,fit)
            dims = (0,) if x.ndim==2 else (0,2,3)
            torch.testing.assert_close(small(x).mean(dims),layer(x).mean(dims))
            torch.testing.assert_close(d.Delta(layer,ref,8,fit)(x),layer(x))

    def test_source_and_parent_rejection(self):
        for key in ("target_reads","U_label_reads","parent_key","side","plan"):
            info = run.signature("wisig","RAD0")
            info[key] = 1
            with self.assertRaises(ValueError):
                run.validate("wisig","RAD0",info)
        for key in ("target_reads","U_label_reads"):
            info = dict(side="wisig",parent="DCR4",target_reads=0,U_label_reads=0)
            info[key] = 1
            with self.assertRaises(ValueError):
                run.validate_cache("wisig",{"side":"wisig"},info)
        with self.assertRaises(ValueError):
            run.signature("lora","RCA5")

    @torch.no_grad()
    def test_shared_state_and_group_prefix(self):
        for i in range(10):
            self.assertEqual(len(set(d.PLANS[k][1] for k in run.keys(i))),1)
        base = d.source.build("RCA5","ECA3",256)
        y = torch.randn(4,256,dtype=torch.complex64)
        data = d.calibrate(base,y)
        for i in (0,9):
            common = None
            for k in run.keys(i):
                net = d.compress(copy.deepcopy(base),k,data)
                if common is None:
                    common = net.prefix(y)
                other = d.build(k,8192)
                self.assertEqual([(n,p.shape) for n,p in net.named_parameters()],
                                 [(n,p.shape) for n,p in other.named_parameters()])
                loaded = d.build(k,256)
                loaded.load_state_dict(net.state_dict(),strict=True)
                self.assertLess(run.stats(loaded)["parameters"],run.stats(base)["parameters"])
                self.assertIs(loaded.base.parent.library.heads[0].blocks[0].mix[0].common,
                              loaded.base.parent.library.heads[7].blocks[0].mix[0].common)
                torch.testing.assert_close(loaded(y),net.finish(common,y))
                torch.testing.assert_close(loaded(y[:1]),loaded(y)[:1],rtol=.001,atol=.001)


if __name__=="__main__":
    unittest.main()
