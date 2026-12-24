import unittest
import torch
from torch import nn
import coherent_phase as q
import coherent_phase_run as run


class ProjectionTests(unittest.TestCase):
    def test_alignment_does_not_cancel_fixed_phase_output(self):
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            turns = torch.polar(torch.ones(3,4,1),torch.randn(3,4,1))
            turns[:,0] = 1.
            rows = x[:,None]*turns
            for y in q.evaluate(rows,q.KEYS).values():
                torch.testing.assert_close(y,x)
            zero = torch.zeros_like(rows)
            for y in q.evaluate(zero,q.KEYS).values():
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue((y==0).all())

    def test_disagreement_has_local_support(self):
        x = torch.ones(3,4,256,dtype=torch.complex64)
        x[:,1,90:120] *= 1.5
        y = q.evaluate(x,q.KEYS)
        self.assertTrue(torch.all(y["ORC0"][:,100].real==1.125))
        self.assertTrue(torch.all(y["ORC3"][:,100].real<y["ORC1"][:,100].real))
        self.assertTrue(torch.all(y["ORC3"][:,100].real<y["ORC2"][:,100].real))
        for r in y.values():
            torch.testing.assert_close(r[:,:90],x[:,0,:90])
            torch.testing.assert_close(r[:,120:],x[:,0,120:])

    def test_packet_local_execution(self):
        class Fold(nn.Module):
            def forward(self,x):
                return x+.01*x.conj()+.002*x.square()
        for n in (256,8192):
            x = torch.randn(5,n,dtype=torch.complex64)
            models = {k:q.Recovery(k,Fold(),n) for k in q.KEYS}
            outputs = q.grouped(models,x)
            for k,m in models.items():
                torch.testing.assert_close(outputs[k][:1],m(x[:1]))
                with self.assertRaises(ValueError):
                    m(x[:,:-1])
                with self.assertRaises(ValueError):
                    m(x.real)
        with self.assertRaises(ValueError):
            run.signature("other","ORC3")
        self.assertTrue(all(run.signature(s,k)["trainable"]==0 for s in run.b.SIDES for k in q.KEYS))


if __name__=="__main__":
    unittest.main()
