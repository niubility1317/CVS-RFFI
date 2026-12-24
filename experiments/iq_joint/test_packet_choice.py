import unittest
import numpy as np
import torch
from torch import nn
import packet_choice as q
from packet_choice_run import allocate


class TinyBackbone(nn.Module):
    cut = "anchor"

    def prefix(self,y):
        return {"base":y,"tc":y*.98,"anchor":y*1.02}

    def finish(self,y,d):
        return (y*1.01,)


class PacketChoiceTests(unittest.TestCase):
    def test_physical_pairs(self):
        r = np.repeat(np.arange(5),5000)
        m = np.arange(len(r))^1
        old = np.concatenate([5000*j+np.arange(0,1920,2) for j in range(5)])
        ids = allocate(r,m,0,old)
        self.assertEqual(len(np.intersect1d(ids,np.r_[old,m[old],m[ids].ravel()])),0)
        self.assertTrue(np.array_equal(r[ids],np.broadcast_to(np.arange(5)[:,None],ids.shape)))
        with self.assertRaises(ValueError):
            allocate(r,m,0,old[:-1])

    def test_paired_events_and_conservative_choice(self):
        scores = torch.tensor([[[0.,1.],[1.,0.]],[[1.,0.],[0.,1.]]])
        values = torch.cat((scores,scores[:,0:1].expand(-1,5,-1)),1)
        target = torch.tensor([[2.,1.],[2.,1.]])
        event,_,_,_ = q.targets(values,target)
        self.assertEqual(event[:,0].tolist(),[1,2])
        self.assertFalse(event[:,1:].any())
        votes = torch.tensor([[[.5]],[[.5]],[[-.9]]])
        self.assertEqual(q.select(votes,0.).item(),1)
        self.assertEqual(q.select(votes,1.).item(),0)
        self.assertEqual(q.select(votes*0,0.).item(),0)

    def test_choices_are_local_and_reproduce_one_observed_output(self):
        torch.manual_seed(194)
        for n in (256,8192):
            net = q.Recovery("SPC1",TinyBackbone(),n).eval()
            z = torch.randn(3,n,dtype=torch.complex64)
            w = net.options(z)
            y,ids = q.grouped({"SPC1":net},z)
            torch.testing.assert_close(y["SPC1"],q.choose(w,ids["SPC1"]))
            torch.testing.assert_close(y["SPC1"][:1],net(z[:1]),atol=.0001,rtol=.0001)
            torch.testing.assert_close(q.describe(w)[:1],q.describe(w[:1]))
            with self.assertRaises(ValueError):
                net(z.real)
            self.assertTrue(all(p.requires_grad==(name.startswith("policies.")) for name,p in net.named_parameters()))


if __name__=="__main__":
    unittest.main()
