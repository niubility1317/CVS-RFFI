import unittest
import torch
import fold_mask as q
from torch import nn


class FoldMaskTests(unittest.TestCase):
    def test_physical_receiver_exclusion(self):
        torch.manual_seed(7091)
        rx = torch.arange(5).repeat_interleave(60)
        obs = torch.randn(3900,q.COUNT+2)
        obs[:,-1] = 1.
        fit = q.solve(q.moments(obs,rx),3900)
        # Change both IQ draws and the clean row of one physical packet.
        obs[[0,1800,3600],-2] += 100
        after = q.solve(q.moments(obs,rx),3900)
        torch.testing.assert_close(fit[0],after[0],rtol=0,atol=0)
        self.assertGreater((fit[1]-after[1]).abs().max().item(),1.e-4)
        rx[0] = 1
        with self.assertRaises(ValueError):
            q.moments(obs,rx)

    def test_vote_shrink(self):
        v = torch.randn(2,5,2,16,2)
        a = q.combine(v,False)
        c = q.combine(v,True)
        self.assertTrue((c.norm(dim=-1)<=a.norm(dim=-1)+1.e-6).all())
        torch.testing.assert_close(q.combine(v[:,:1].expand_as(v),True),v[:,0])
        self.assertTrue(torch.isfinite(q.combine(v*0,True)).all())

    def test_sensitivity_and_batch_independence(self):
        for n in (256,8192):
            y = torch.randn(4,n,dtype=torch.complex64)
            z = y+.2*torch.randn_like(y)
            data = q.describe(y,z)
            fixed = torch.randn(4,6)
            obs = q.measure(data,fixed,lambda t:t.real[:,:6],False)
            self.assertTrue(obs.isfinite().all())
            self.assertGreater(obs[:,:-2].norm().item(),0)
            net = q.Recovery("FMC1",nn.Identity(),n)
            net.coeff.normal_()
            w = net.estimate(data)
            self.assertTrue((q.rms(w-z)<=.03501*q.rms(z)).all())
            torch.testing.assert_close(net.estimate(q.describe(y[:1],z[:1])),w[:1],
                                       rtol=.0001,atol=.0001)
            with self.assertRaises(ValueError):
                net(y.real)


if __name__=="__main__":
    unittest.main()
