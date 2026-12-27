import unittest
import torch
from torch import nn
import cycle_blend as q


class Body(nn.Module):
    cut = "base"
    def __init__(self):
        super().__init__()
        self.rows = 0

    def prefix(self,y):
        return {"base":y,"tc":y}

    def finish(self,y,parts):
        return self(y),None,None

    def forward(self,y):
        self.rows += len(y)
        return y*(1.+.1*y.abs().square())


class Tests(unittest.TestCase):
    def test_coherence(self):
        torch.manual_seed(37)
        torch.set_num_threads(2)
        for n,p in q.PERIOD.items():
            x = torch.randn(4,p,dtype=torch.complex64)
            waves = x.repeat(1,n//p+1)[:,:n]
            phase = torch.exp(1j*torch.arange(n)*.007)
            torch.testing.assert_close(q.coherence(waves*phase),torch.ones(4,1),rtol=.0001,atol=.0001)
            self.assertLess(q.coherence(torch.randn_like(waves)).max(),.01)
            zero = torch.zeros(4,1)
            noise = waves*.9
            repeat = x.repeat(1,n//p+1)[:,:n]*.02j
            torch.testing.assert_close(q.blend("CMX3",waves,repeat,noise,zero),noise)
            torch.testing.assert_close(q.blend("CMX3",waves,repeat,noise,zero+1),waves+repeat)

    def test_shared_anchor(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            body = Body()
            field = q.cycle_field.Field(n)
            field.head[-1].weight.data.normal_(0.,.02)
            models = {k:q.Recovery(k,body,n,field) for k in q.KEYS}
            with torch.no_grad():
                waves = q.grouped(models,x)
                self.assertEqual(body.rows,5*len(x))
                for k,m in models.items():
                    torch.testing.assert_close(waves[k],torch.cat([m(t[None]) for t in x]),atol=.001,rtol=.001)
                    with self.assertRaises(ValueError):
                        m(x.real)
                    with self.assertRaises(ValueError):
                        m(x[:,:-1])
                a = q.measure(m,x)
                expected = q.odd_probe.Recovery("OPR3",body,n)(x)
                torch.testing.assert_close(a[2],expected)
            with self.assertRaises(ValueError):
                q.Recovery("RPA7",body,n)


if __name__=="__main__":
    unittest.main()
