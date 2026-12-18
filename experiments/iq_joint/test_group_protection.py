import unittest
import torch
from torch.nn import functional as F
import group_protection_run as g
from predict import modes

m=g.m


class GroupTests(unittest.TestCase):
    def test_compensation_and_fold_exclusion(self):
        ref=torch.zeros(4,dtype=torch.long)
        rx=torch.tensor([1,1,3,3])
        scores=torch.zeros(5,4,m.N,2,requires_grad=True)
        obs=torch.zeros(4,m.N,9)
        obs[0,1,0]=obs[1,0,0]=1.
        obs[1,2:,0]=1.
        types=F.one_hot(torch.arange(4)%2,2).float()
        v,pooled=g.risk(scores,ref,obs,rx,types,False)
        b,by_g=g.risk(scores,ref,obs,rx,types,True)
        torch.testing.assert_close(v,b)
        torch.testing.assert_close(pooled,torch.zeros_like(pooled))
        self.assertGreater(by_g[0],0.)
        self.assertEqual(by_g[1],0.)
        grad=torch.autograd.grad((by_g-b).sum(),scores)[0]
        self.assertFalse(grad[rx,torch.arange(4)].any())
        self.assertTrue(grad[0,0].any())

    def test_reference_zero_and_conservation(self):
        scores=torch.randn(5,6,m.N,2)
        ref=torch.tensor([0,m.CONTROL]*3)
        a,c=g.offset(scores,ref)
        rows=torch.arange(len(ref))
        self.assertFalse(a[:,rows,ref].any() or c[:,rows,ref].any())
        for rule in ["consistent","agreement","time_control"]:
            keep=g.projected(torch.zeros_like(scores),ref,rule).argmax(1)
            self.assertTrue(torch.equal(keep,ref))
        raw=torch.zeros_like(scores)
        raw[:,:,1,0]=1.
        raw[:,:,1,1]=-.2
        self.assertTrue(torch.equal(g.projected(raw,ref,"agreement").argmax(1),ref))

    def test_amplitude_and_direction(self):
        z=torch.randn(4,256,dtype=torch.complex64)
        atoms=torch.randn(4,17,256,dtype=torch.complex64)
        s=torch.rand(5,4,17,4,2)
        _,w,ref=m.design(torch.randn(4,2048),atoms,s,s)
        scores=torch.zeros(5,4,m.N,2)
        scores[:,:3,m.GRID.index((0,-.5,0.)),0]=.5
        w[1,g.FREQUENCY[m.GRID.index((0,-.5,0.))]]=0.
        moves=[g.choose(k,z,(atoms,w,ref),scores) for k in g.ARMS[:3]]
        for out,weights in moves:
            torch.testing.assert_close((out-z).norm(dim=1),(moves[0][0]-z).norm(dim=1))
            self.assertTrue(torch.equal(out[-1],z[-1]))
        self.assertFalse(moves[0][1][:,9:].any())
        self.assertFalse(moves[1][1][0,:9].any())
        self.assertTrue(torch.equal(moves[0][1][1],moves[1][1][1]))
        self.assertTrue(moves[2][1][0,1:9].any() and moves[2][1][0,9:].any())

    def test_source_paths_and_roles(self):
        for i,key in enumerate(g.ARMS):
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                spec=g.metadata(side,key)
                self.assertTrue(spec["bank"].endswith(g.old.RUN+"/"+side))
                self.assertEqual(spec["grouped"],bool(i//8%2))
                self.assertEqual(spec["noise"],i>=16)
                self.assertEqual(spec["updates"],2400 if i%8==0 else 0)
        for args in (("train","wisig","GPR1"),("predict","both","GPR0"),
                     ("score","lora","GPR0"),("train","wisig","JFR0")):
            with self.assertRaises(ValueError):
                g.run(*args)
