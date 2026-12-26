import unittest
import torch
from torch import nn
import group_margin as q
import group_margin_run as run


class Tests(unittest.TestCase):
    def test_empty_cells_and_relative_error(self):
        torch.set_num_threads(2)
        x=torch.tensor([[[1.,.8],[.8,1.]],[[1.,-.2],[-.2,1.]],[[0.,0.],[0.,0.]]]).double()
        w,h=q.regret_fit(x,torch.tensor([1,1,0]))
        self.assertLess(w.item(),.3/1.042)
        self.assertLess(h[-1,0].item(),h[0,0].item())
        with self.assertRaises(ValueError):
            q.regret_fit(x,torch.zeros(3))

    def test_exclusion_and_pairing(self):
        torch.set_num_threads(2)
        torch.manual_seed(123)
        obs=torch.randn(3900,q.COUNT+2)
        obs[:,-1]=1
        clean=torch.randn(300,2)
        rx=torch.arange(300)%5
        g,n=q.moments(obs,rx,clean)
        torch.testing.assert_close(g.sum(1),q.base.moments(obs,rx))
        w,h=q.solve(g,n,"GMR3")
        g[0]*=11
        w2,h2=q.solve(g,n,"GMR3")
        torch.testing.assert_close(w[0],w2[0],rtol=0.,atol=0.)
        self.assertFalse(torch.equal(w[1],w2[1]))
        with self.assertRaises(ValueError):
            q.moments(obs,rx.roll(1)[:-1],clean)

    def test_one_packet_and_matrix(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            model=q.Recovery("GMR3",nn.Identity(),n)
            model.coeff.normal_()
            y=torch.randn(2,n,dtype=torch.complex64)
            z=model(y)
            for j in range(2):
                torch.testing.assert_close(z[j:j+1],model(y[j:j+1]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                model(y.real)
        self.assertEqual(len(run.tasks()),12)
        with self.assertRaises(ValueError):
            run.signature("wisig","RXT0")


if __name__=="__main__":
    unittest.main()
