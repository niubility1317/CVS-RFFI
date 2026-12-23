import unittest
import torch
from torch import nn
import paired_front as q


class FrontTests(unittest.TestCase):
    @torch.no_grad()
    def test_rotation_and_independent_bursts(self):
        torch.manual_seed(87)
        for n in (256,8192):
            net = q.Cleaner(n)
            y = torch.randn(3,n,dtype=torch.complex64)
            noise,scale = net(y)
            rotated,amp = net(1.5j*y)
            torch.testing.assert_close(rotated,1.5j*noise,atol=.00001,rtol=.001)
            torch.testing.assert_close(scale,amp)
            torch.testing.assert_close(net(y[:1])[0],noise[:1],atol=.00001,rtol=.001)
            with self.assertRaises(ValueError):
                q.Recovery("PNF1",nn.Identity(),n)(y.real)

    def test_clean_guard_and_noise_reference(self):
        torch.manual_seed(42)
        net = q.Cleaner(256)
        clean = torch.randn(4,256,dtype=torch.complex64)
        signal = torch.cat((clean,clean,clean))
        level = torch.cat((torch.ones(8,1)*.1,torch.zeros(4,1)))
        y = signal+level*torch.randn_like(signal)
        loss,metrics = q.objective(net,y,signal,level)
        loss.backward()
        self.assertGreater(float(net.estimate[-1].weight.grad.norm()),0.)
        self.assertTrue(torch.isfinite(metrics).all())
        def oracle(t):
            return t-signal,level/q.rms(t)
        _,m = q.objective(oracle,y,signal,level)
        self.assertLess(m[1:5].abs().max().item(),1.e-6)


if __name__=="__main__":
    unittest.main()
