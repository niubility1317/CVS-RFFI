import tempfile
from pathlib import Path
import unittest
import torch
import numpy as np
from efficient_run import ThreeVisits, ARMS, model, loss, read_cache, steps, paired_loss
from medium import loss as original
from predict import modes
import bindings as b


class EfficiencyTests(unittest.TestCase):
    def test_fast_coverage_and_roles(self):
        for side,size,nL,half in [("wisig",62700,6300,48),("lora",27700,2800,8)]:
            sample = ThreeVisits(np.arange(size)^1,nL,side,True,extra=1)
            seen = np.zeros((size,2,3),bool)
            for _ in range(steps(side,"Q4")):
                ids,slots,mask = sample.plan(half)
                self.assertFalse(mask[ids>=nL].any())
                self.assertTrue((mask[ids<nL].sum(1)==1).all())
                np.testing.assert_array_equal(slots[:len(ids)//2],slots[len(ids)//2:])
                for k in (0,1):
                    take = ~mask[:,k]
                    seen[ids[take],k,slots[take,k]%3] = True
            self.assertTrue(seen.all())
            sample.validate_coverage(sample.coverage())
            self.assertEqual(sample.coverage()["U"]["corrupt"],6*(size-nL))

    def test_wrong_cache_and_reader(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for side,seed in (("wisig",2026092702),("lora",2026092701)):
                torch.save(dict(side=side,source=str(b.PARENT/side),reader_seed=seed),
                           p/"clean.pt")
                with self.assertRaisesRegex(ValueError,"Wrong teacher"):
                    read_cache("lora",p)

    def test_cached_objective_and_inference(self):
        torch.set_num_threads(2)
        class Reader(torch.nn.Module):
            def forward(self,x):
                h=x[:,:16].flatten(1)
                return h[:,:10],h
        ref=Reader()
        x=torch.randn(2,256,dtype=torch.complex64).repeat_interleave(2,0)
        y=x+.03*torch.randn_like(x)
        z=torch.zeros(len(x),dtype=torch.long)
        ground=torch.view_as_real(x)
        cache=(ground,*ref(ground))
        for key in ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            net=model(key)
            value,keep=loss(net,key,ref,torch.view_as_real,x,y,x,z,"lora",cache)
            if key=="Q0":
                baseline,mask=original(net,"U3",ref,torch.view_as_real,x,y,x,z,"lora")
                torch.testing.assert_close(baseline,value)
                self.assertTrue(torch.equal(keep,mask))
            value.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(net(y[:1]),net(y)[:1],atol=2e-5,rtol=1e-4)
        h=torch.eye(2).repeat_interleave(2,0)
        self.assertLess(paired_loss(h,torch.ones(4)),1e-6)
        self.assertGreater(paired_loss(h[[0,2,1,3]],torch.ones(4)),.99)
