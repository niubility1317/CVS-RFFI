import unittest
import torch
from torch import nn
import folded_edit as q


class Tests(unittest.TestCase):
    def test_native_response(self):
        torch.manual_seed(43)
        torch.set_num_threads(2)
        for n in (256,8192):
            m = q.Recovery("FSV3",nn.Identity(),n)
            p = q.PERIOD[n]
            motif = torch.randn(5,p,dtype=torch.complex64)
            y = motif.repeat(1,n//p+1)[:,:n]+.3*torch.randn(5,n,dtype=torch.complex64)
            self.assertTrue(torch.equal(m(y),y))
            def reader(x):
                return x[:,:6].real
            clean = y+.2*torch.randn_like(y)
            for k in q.KEYS:
                m.zero_grad(set_to_none=True)
                loss,_ = q.objective(k,m(y),clean,y,reader(clean),reader(y),
                                     reader if k!="FSV0" else None,y,2)
                loss.backward()
                self.assertGreater(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True),0.)
            with torch.no_grad():
                m.frames.net[-1].weight.normal_(0.,.5)
                z = m(y)
                self.assertGreater((z-y).abs().mean(),.001)
                self.assertLessEqual((q.rms(z-y)/q.rms(y)).amax(),.08001)
                torch.testing.assert_close(z,torch.cat([m(t[None]) for t in y]),rtol=.001,atol=.001)
                torch.testing.assert_close(m(1j*y),1j*z,rtol=.001,atol=.001)
                self.assertTrue(m(torch.ones_like(y)).isfinite().all())
                with self.assertRaises(ValueError):
                    m(y.real)
                with self.assertRaises(ValueError):
                    m(y[:,:-1])
        with self.assertRaises(ValueError):
            q.Recovery("SFQ3",nn.Identity(),256)
        with self.assertRaises(ValueError):
            q.group_keys(4)

    def test_coverage_including_partial_cycle(self):
        torch.set_num_threads(2)
        a = q.SpectralEdit()
        with torch.no_grad():
            a.net[-1].bias[0] = torch.atanh(torch.tensor(.5))
            for n in (256,8192):
                y = torch.randn(2,n,dtype=torch.complex64)
                torch.testing.assert_close(a(y,torch.zeros_like(y)),y*.5,rtol=.0001,atol=.0001)


if __name__=="__main__":
    unittest.main()
