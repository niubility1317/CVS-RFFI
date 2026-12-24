import unittest
from pathlib import Path
import torch
from torch import nn
import phase_projection as q
import phase_projection_run as run


class Nonlinear(nn.Module):
    def forward(self,y):
        return .6*y+.2*y.conj()+.05*y.square()+.04*y.pow(3)


class ProjectionTests(unittest.TestCase):
    def test_two_and_four_rotations(self):
        # Even terms cancel in both projections. The conjugate and cubic
        # harmonics cancel only in the four-phase average.
        for n,batch in ((256,140),(8192,14)):
            y = torch.randn(batch,n,dtype=torch.complex64)
            for i in (0,1):
                a,c = q.group_keys(i)
                models = {k:q.Recovery(k,Nonlinear(),n) for k in (a,c)}
                result = q.grouped(models,y)
                torch.testing.assert_close(result[a],.6*y+.2*y.conj()+.04*y.pow(3))
                torch.testing.assert_close(result[c],.6*y)
                for k,p in ((a,-1),(c,1j)):
                    torch.testing.assert_close(models[k](p*y),p*result[k])
                    torch.testing.assert_close(models[k](y[:1]),result[k][:1])
                with self.assertRaises(ValueError):
                    models[c](y[:,:-1])
                with self.assertRaises(ValueError):
                    models[a](y.real)

    def test_scope_and_dimensions(self):
        with self.assertRaises(ValueError):
            q.grouped({k:q.Recovery(k,nn.Identity(),256) for k in q.KEYS},torch.randn(2,256,dtype=torch.complex64))
        with self.assertRaises(ValueError):
            q.group_keys(-1)
        self.assertEqual(len(run.tasks()),18)
        for side in run.b.SIDES:
            for k in q.KEYS:
                spec = run.signature(side,k)
                self.assertEqual(Path(spec["parent"]).parts[-3:],(side,spec["parent_key"],"final.pt"))
                self.assertEqual(spec["trainable"],0)
                self.assertEqual(spec["new_steps"],0)
        with self.assertRaises(ValueError):
            run.signature("other","PHC3")


if __name__=="__main__":
    unittest.main()
