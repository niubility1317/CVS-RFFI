import unittest
import torch
import probe_reliability as q
from test_peer_cycle import Fake


class Tests(unittest.TestCase):
    def test_constant_and_opposed(self):
        r = torch.tensor([0.,.25,1.])
        torch.testing.assert_close(q.reliability(r),torch.tensor([0.,.4,1.]))
        for n in (256,8192):
            z = torch.randn(2,n,dtype=torch.complex64)
            period = torch.randn_like(z)*.01
            step = torch.randn_like(z)*.01
            zero = torch.zeros_like(z.real)
            odd = torch.zeros(2,2,n,dtype=z.dtype)
            terms = (z,step,zero,zero[:,:1],step*0,odd)
            expected = z+q.cmx.coherence(z)*period
            for u in q.evaluate(period,terms,q.KEYS).values():
                torch.testing.assert_close(u,expected)

    @torch.no_grad()
    def test_single_packet(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            parent = q.cmx.Recovery("CMX3",Fake(),n)
            models = {k:q.Recovery(k,parent.backbone,n) for k in q.KEYS}
            for net in models.values():
                net.load_state_dict(parent.state_dict(),strict=True)
            for k,t in q.grouped(models,y).items():
                torch.testing.assert_close(t,torch.cat([models[k](u[None]) for u in y]),atol=.001,rtol=.001)
                with self.assertRaises(ValueError):
                    models[k](y.real)
                with self.assertRaises(ValueError):
                    models[k](y[:,:-1])
