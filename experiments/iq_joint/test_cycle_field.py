import unittest
import torch
from torch import nn
import cycle_field as q


class CycleTest(unittest.TestCase):
    @torch.no_grad()
    def test_native_rotation_and_bound(self):
        torch.manual_seed(18)
        for n in (256,8192):
            field = q.Field(n)
            data = tuple(torch.randn(2,n,dtype=torch.complex64) for _ in range(5))
            self.assertEqual(float(field(data).abs().max()),0.)
            nn.init.normal_(field.head[-1].weight)
            delta = field(data)
            self.assertTrue((q.rms(delta)<=.12001*q.rms(data[-1])).all())
            torch.testing.assert_close(delta*1.5j,field(tuple(t*1.5j for t in data)),atol=2e-5,rtol=.001)
            torch.testing.assert_close(delta[:1],field(tuple(t[:1] for t in data)),atol=.0001,rtol=.001)

    def test_optimize_field_only(self):
        net = q.Recovery("CGR7",nn.Identity(),256)
        reader = nn.Linear(256,6).requires_grad_(False)
        data = tuple(torch.randn(10,256,dtype=torch.complex64) for _ in range(5))
        x = data[0]
        def scores(z):
            return reader(z.real),z.abs()
        loss,_ = q.objective(net,data,x,reader(x.real),reader(data[-1].real),scores,1.)
        loss.backward()
        self.assertGreater(float(net.field.head[-1].weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in reader.parameters()))
        with self.assertRaises(ValueError):
            net(torch.randn(1,256))
        with self.assertRaises(ValueError):
            q.grouped({"CGR7":net,"CGR3":q.Recovery("CGR3",nn.Identity(),256)},x)


if __name__=="__main__":
    unittest.main()
