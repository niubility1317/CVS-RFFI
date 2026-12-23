import unittest
import torch
from torch import nn
import receiver_filter as q


class ReceiverTests(unittest.TestCase):
    def test_shared_response(self):
        x = torch.randn(28,256,dtype=torch.complex64)
        x = torch.cat((x[:24],x))
        a,b = q.perturb(x,x,torch.Generator().manual_seed(850))
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(a[:24],a[24:48])
        self.assertFalse(torch.equal(a,x))
        with self.assertRaises(ValueError):
            q.perturb(x[:40],x[:40],None)

    def test_bound_and_isolation(self):
        torch.manual_seed(37)
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            y = torch.randn_like(x)
            net = q.Recovery("RCF1",nn.Identity(),n)
            torch.testing.assert_close(net.field(y,x),x)
            nn.init.normal_(net.field.law[-1].weight)
            z = net.field(y,x)
            self.assertTrue((q.rms(z-x)<=.10001*q.rms(x)).all())
            torch.testing.assert_close(z[:1],net.field(y[:1],x[:1]),rtol=.0001,atol=.0001)
            self.assertTrue(torch.isfinite(net.field(0*y,x)).all())
            with self.assertRaises(ValueError):
                net(y.real)
            with self.assertRaises(ValueError):
                net(y[:,:-1])

    def test_guide_gradient(self):
        x = torch.randn(52,256,dtype=torch.complex64)
        base = x+.10*torch.randn_like(x)
        def reader(y):
            return y.real[:,:6]
        net = q.Recovery("RCF1",nn.Identity(),256)
        loss,_ = q.objective(net,x,base,x,reader(x),reader(base),reader,torch.Generator())
        loss.backward()
        self.assertGreater(net.field.law[-1].weight.grad.norm().item(),0.)


if __name__=="__main__":
    unittest.main()
