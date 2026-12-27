import unittest
import torch
import consensus_bias as q
from test_peer_cycle import Fake


class Tests(unittest.TestCase):
    def test_opposed_motion(self):
        torch.set_num_threads(2)
        x = torch.randn(2,256,dtype=torch.complex64)
        step = .01*q.tangent(x,torch.randn_like(x),True)
        _,confidence,outputs = q.evaluate(x,x-step,x+step,q.KEYS)
        torch.testing.assert_close(confidence,torch.zeros_like(confidence))
        torch.testing.assert_close(outputs['CAG3'],x-step)
        _,same,_ = q.evaluate(x,x+step,x+step,q.KEYS)
        self.assertGreater(float(same.mean()),.98)

    @torch.no_grad()
    def test_same_parent_and_bound(self):
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            parent = q.cmx.Recovery("CMX3",Fake(),n)
            models = {k:q.Recovery(k,parent.backbone,n) for k in q.KEYS}
            for m in models.values():
                m.load_state_dict(parent.state_dict(),strict=True)
            anchor = parent(y)
            for k,t in q.grouped(models,y).items():
                self.assertLessEqual(float((q.rms(t-anchor)/q.rms(parent.backbone(y))).max()),.02001)
                torch.testing.assert_close(t,torch.cat([models[k](u[None]) for u in y]),atol=.001,rtol=.001)
                with self.assertRaises(ValueError):
                    models[k](y.real)
