import unittest
import torch
from torch import nn
import hardware_probe as q


class Tests(unittest.TestCase):
    def test_projection(self):
        torch.set_num_threads(2)
        torch.manual_seed(32)
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            phi = q.span(x)
            d = phi[:,0]+.4j*phi[:,7]
            a,b,r = q.split(x,d)
            torch.testing.assert_close(a+b,d)
            self.assertLess(b.norm(),.1*d.norm())
            self.assertGreater(r.min(),.95)
            angle = torch.polar(torch.ones(4,1),torch.randn(4,1))
            c,_,s = q.split(x*angle,d*angle)
            torch.testing.assert_close(c,a*angle,rtol=.001,atol=.001)
            torch.testing.assert_close(s,r)
            self.assertTrue(q.split(x,torch.zeros_like(x))[2].eq(0).all())

    def test_inference(self):
        torch.set_num_threads(2)
        torch.manual_seed(27)
        class Edit(nn.Module):
            def forward(self,y):
                return y*(1+.2*y.abs().square())
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            models = {k:q.Recovery(k,Edit(),n) for k in q.KEYS}
            waves = q.grouped(models,x)
            for k,m in models.items():
                z = m.backbone(x)
                self.assertGreater((waves[k]-z).abs().max(),0)
                self.assertLessEqual((q.rms(waves[k]-z)/q.rms(z)).amax(),.04001)
                torch.testing.assert_close(waves[k],torch.cat([m(t[None]) for t in x]),atol=.001,rtol=.001)
                with self.assertRaises(ValueError):
                    m(x.real)
                with self.assertRaises(ValueError):
                    m(x[:,:-1])
        with self.assertRaises(ValueError):
            q.Recovery("OPR3",nn.Identity(),256)
        with self.assertRaises(ValueError):
            q.group_keys(1)


if __name__=="__main__":
    unittest.main()
