import unittest
import torch
from torch import nn
import noise_extrapolation as q
import noise_extrapolation_run as r


class Toy(nn.Module):
    def forward(self,x):
        return x+.15*x*x.abs().square()


class TestExtrapolation(unittest.TestCase):
    def test_inverse_variance_polynomial(self):
        a,b=torch.randn(2,9,256,dtype=torch.complex64)
        d1,d2=a+b,2*a+4*b
        torch.testing.assert_close(q.response(d1,d2,1.,True),b-a)
        torch.testing.assert_close(q.response(d1,d2,0.,True),-d1)
        z=torch.ones_like(d1)
        scale=torch.ones_like(d1.real)
        outputs=q.evaluate((z,d1,scale,scale[:,:1]*0,d2,scale),q.KEYS)
        torch.testing.assert_close(outputs["NSE3"],z)
        self.assertTrue((q.rms(outputs["NSE1"]-z)<=.040001).all())

    def test_native_independent_probes_and_freeze(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            y=torch.randn(3,n,dtype=torch.complex64)
            models={k:q.Recovery(k,Toy(),n) for k in q.KEYS}
            result=q.grouped(models,y)
            for k,m in models.items():
                for i in range(len(y)):
                    torch.testing.assert_close(m(y[i:i+1]),result[k][i:i+1])
                with self.assertRaises(ValueError):
                    m(y[:,:-1])
                with self.assertRaises(ValueError):
                    m(y.real)
            for x in q.grouped({k:q.Recovery(k,nn.Identity(),n) for k in q.KEYS},y).values():
                torch.testing.assert_close(x,y)
        self.assertEqual(len(r.tasks()),14)
        with self.assertRaises(ValueError):
            r.signature('lora','APS3')


if __name__=="__main__":
    unittest.main()
