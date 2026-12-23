import unittest
import torch
from torch import nn
import local_risk as q


class LocalRiskTests(unittest.TestCase):
    def test_equal_removal_energy(self):
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            noise = torch.randn_like(y)
            noise[1]=0
            mu = torch.rand(3,n//8)
            sigma = torch.rand_like(mu)
            a,b = q.gains(mu,sigma,noise)
            torch.testing.assert_close((a*noise).norm(dim=1),(b*noise).norm(dim=1))
            self.assertTrue(torch.isfinite(b).all())
            torch.testing.assert_close(a[:1],q.gains(mu[:1],sigma[:1],noise[:1])[0])
            self.assertTrue((a>=0).all() and (a<=1).all())

    def test_projection_and_training(self):
        torch.manual_seed(91)
        y=torch.randn(4,256,dtype=torch.complex64)
        s=torch.randn_like(y)
        torch.testing.assert_close(q.coefficient(y,y,y-s),torch.zeros(4,32))
        net=q.Recovery('LRC1',nn.Identity(),256)
        loss,_=q.objective(net,y,s)
        loss.backward()
        self.assertGreater(float(net.risk.output.weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in net.cleaner.parameters()))
        with self.assertRaises(ValueError):
            net(y.real)


if __name__=="__main__":
    unittest.main()
