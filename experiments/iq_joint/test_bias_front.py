import unittest
import torch
import bias_front as q


class ConditionalTests(unittest.TestCase):
    def test_bias_and_variance(self):
        e = torch.randn(8,6,256,dtype=torch.complex64)
        mean,bias,var = q.decompose(e)
        torch.testing.assert_close(bias+var,e.abs().square().mean((0,2)))
        torch.testing.assert_close(var,e.var(0).mean(1))
        common = torch.ones_like(e)*(1+1j)
        _,b,v = q.decompose(common)
        torch.testing.assert_close(b,torch.full_like(b,2.))
        self.assertEqual(float(v.abs().max()),0.)

    def test_conditional_bias_penalty(self):
        clean = torch.ones(8,256,dtype=torch.complex64)
        level = torch.ones(8,1)*.1
        level[-4:] = 0
        def loss(direction):
            y = clean.clone()
            y[:2] += .1j
            y[2:4] += direction*.1j
            def zero(t):
                return torch.zeros_like(t),level/q.rms(t)
            old,_ = q.base.objective(zero,y,clean,level)
            new,log = q.objective(zero,y,clean,level)
            torch.testing.assert_close(new-old,.9*log[-1])
            self.assertGreater(float(new),0.)
            return float(new-old)
        self.assertGreater(loss(1.),0.)
        self.assertLess(loss(-1.),0.)


if __name__=="__main__":
    unittest.main()
