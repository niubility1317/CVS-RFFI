import unittest
import torch
import projected_consistency as q
from test_peer_cycle import Fake


class Tests(unittest.TestCase):
    def test_adjoint_and_normal_equation(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            z = torch.randn(2,n,dtype=torch.complex64)
            v = torch.randn_like(z)
            a = q.design(z)
            h = torch.randn(2,a.size(1),dtype=z.dtype)
            def inner(u,t):
                return (u.conj()*t).real.mean(1)
            torch.testing.assert_close(inner(z,q.adjoint(v,h)),inner(q.predict(a,h),v))
            w = q.coefficients(a,v)
            residual = v-q.predict(a,w)
            torch.testing.assert_close((a.conj()*residual[:,None]).mean(2),.002*w,atol=1.e-5,rtol=1.e-5)
            change = q.correction(z,v)
            self.assertLessEqual(float((q.rms(change)/q.rms(z)).max()),.02001)
            self.assertLess(float(inner(change,z).abs().max()),1.e-5)

    @torch.no_grad()
    def test_same_waveform_and_controls(self):
        torch.manual_seed(42)
        for n in (256,8192):
            y = torch.randn(2,n,dtype=torch.complex64)
            m = {k:q.Recovery(k,Fake(),n).eval() for k in q.KEYS}
            seed = next(iter(m.values()))
            for net in m.values():
                net.load_state_dict(seed.state_dict(),strict=True)
            w = q.grouped(m,y)
            for k,net in m.items():
                torch.testing.assert_close(w[k],torch.cat([net(x[None]) for x in y]),atol=.001,rtol=.001)
                with self.assertRaises(ValueError):
                    net(y[:,:-1])
            torch.testing.assert_close(w["VPR1"]-w["VPR0"],w["VPR3"]-w["VPR2"])
