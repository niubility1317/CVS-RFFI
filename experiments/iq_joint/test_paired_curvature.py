import unittest
from torch import nn
import torch
import paired_curvature as q
import paired_curvature_run as run


class ProbeTests(unittest.TestCase):
    def test_cancel_linear_part_without_correcting_linear_signals(self):
        class Linear(nn.Module):
            def forward(self,y):
                return y-.5*y.conj()+.1*y.roll(1,1)
        net = Linear()
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            x[0].zero_()
            v = q.directions(n)
            a = q.probe(net,x,v)
            b = q.probe(net,x,-v.flip(0))
            for value,other in zip(a,b,strict=True):
                torch.testing.assert_close(value,other)
            for z in q.evaluate(a,q.KEYS).values():
                torch.testing.assert_close(net(x),z)

    def test_sign_and_spatial_agreement(self):
        z = torch.ones(2,256,dtype=torch.complex64)
        delta = .15*(1+1j)*z
        trust = torch.ones_like(z.real)
        trust[:,:128] = 0.
        avg,gated,correct,guarded = q.evaluate((z,delta,trust,None),q.KEYS).values()
        torch.testing.assert_close(avg+correct,2*z)
        torch.testing.assert_close(gated+guarded,2*z)
        torch.testing.assert_close(gated[:,:128],z[:,:128])
        self.assertTrue((gated[:,128:].imag>0).all())
        for out in (avg,gated,correct,guarded):
            self.assertTrue((q.rms(out-z)<.04).all())

    def test_nonlinear_response_is_packet_local_and_uses_fixed_draws(self):
        class Power(nn.Module):
            def forward(self,y):
                return y+.8*y.abs().square()*y
        for n in (256,8192):
            y = torch.randn(5,n,dtype=torch.complex64)
            x = {k:q.Recovery(k,Power(),n) for k in q.KEYS}
            state = torch.random.get_rng_state()
            pred = q.grouped(x,y)
            for k,m in x.items():
                torch.testing.assert_close(pred[k][2:3],m(y[2:3]))
                self.assertGreater((pred[k]-m.backbone(y)).abs().mean().item(),1.e-5)
                with self.assertRaises(ValueError):
                    m(y[:,:-1])
                with self.assertRaises(ValueError):
                    m(y.real)
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            self.assertTrue((q.noise_scale(y)<=.2*q.rms(y)).all())
        with self.assertRaises(ValueError):
            run.signature('unknown','APS3')
        self.assertEqual(len(run.tasks()),14)


if __name__=='__main__':
    unittest.main()
