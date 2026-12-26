import unittest
import torch
from torch import nn
import repeat_margin as q


class Tests(unittest.TestCase):
    def test_rival(self):
        torch.set_num_threads(2)
        scores = torch.randn(3900,6)
        clean = torch.randn(300,6)
        c = q.competitor(scores,clean)
        self.assertTrue(torch.equal(c[:1800],c[1800:3600]))
        self.assertFalse(torch.any(c[:1800]==clean.argmax(1).repeat_interleave(6)))
        with self.assertRaises(ValueError):
            q.competitor(scores[:-1],clean)
        with self.assertRaises(ValueError):
            q.Recovery("GMR3",nn.Identity(),256)
        with self.assertRaises(ValueError):
            q.group_keys(1)

    def test_invariant_projection(self):
        torch.manual_seed(29)
        a = torch.randn(17,8,dtype=torch.float64)
        g = a.T@a
        x = torch.randn(8,dtype=torch.float64)
        out,_ = q.shrink(g,-g,x,34)
        torch.testing.assert_close(out,torch.zeros_like(x))
        out,h = q.shrink(g,g,x,34)
        rhs = torch.linalg.solve(g+torch.diag(.04*g.diagonal()+.002*34),g@x)
        torch.testing.assert_close(out,rhs)
        self.assertTrue(0<h[0]<=h[2]<1)

    def test_slope_reuse_and_native_length(self):
        torch.manual_seed(6)
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            scores = torch.randn(3,6)
            data = q.describe(y,y+.2*torch.randn_like(y))
            def read(t):
                return t[:,:6].real
            for plain in (True,False):
                r = q.slopes(data,scores,read,(scores.argmax(1)+1)%6,plain)
                torch.testing.assert_close(r[:,0],q.base.slope(data,scores,read,plain))
            net = q.Recovery("SJR3",nn.Identity(),n)
            net.coeff.normal_(std=.1)
            torch.testing.assert_close(net(y),torch.cat([net(t[None]) for t in y]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                net(y.real)


if __name__=="__main__":
    unittest.main()
