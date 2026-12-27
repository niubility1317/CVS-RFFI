import unittest
import torch
from torch import nn
import band_noise as q


class Tests(unittest.TestCase):
    def test_spectral_conservation(self):
        torch.manual_seed(35)
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(4,n,dtype=torch.complex64)
            noise = torch.randn_like(y)*.1
            parts = q.components(y,noise)
            torch.testing.assert_close(q.remove(parts,"SNG0")+q.remove(parts,"SNG1"),.5*noise)
            aligned = q.components(y,.25*y)
            self.assertLess(q.remove(aligned,"SNG3").abs().max(),1.e-4)
            self.assertTrue(torch.isfinite(q.remove(q.components(y,y),"SNG2")).all())
            for k in q.KEYS:
                torch.testing.assert_close(q.remove(q.components(y,torch.zeros_like(y)),k),torch.zeros_like(y))

    def test_deployment(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        for n in (256,8192):
            den = q.Cleaner(n).eval()
            models = {k:q.Recovery(k,nn.Identity(),n,den) for k in q.KEYS}
            y = torch.randn(4,n,dtype=torch.complex64)
            with torch.no_grad():
                results = q.grouped(models,y)
                for k,m in models.items():
                    torch.testing.assert_close(results[k],torch.cat([m(z[None]) for z in y]),atol=.001,rtol=.001)
                    with self.assertRaises(ValueError):
                        m(y.real)
                    with self.assertRaises(ValueError):
                        m(y[:,:-1])
        with self.assertRaises(ValueError):
            q.Recovery("BVC1",nn.Identity(),n)


if __name__=="__main__":
    unittest.main()
