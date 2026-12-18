import unittest
import torch
import paired_ranking_run as r
from predict import modes


class PairTests(unittest.TestCase):
    def test_draw_and_receiver_isolation(self):
        ids=torch.arange(400).repeat_interleave(25)
        code=torch.arange(25).repeat(400)
        info=torch.stack([ids,ids//80,code,code%6],1)
        flags=torch.zeros(10000,3,dtype=torch.bool)
        flags[:250,0]=True
        def draw(t,hard):
            return r.replay_indices(info,t,hard,torch.Generator().manual_seed(78))
        hard=draw(flags,True)
        base=draw(flags,False)
        self.assertTrue(torch.equal(info[hard[:,:24]]+torch.tensor([0,0,18,0]),info[hard[:,24:48]]))
        self.assertTrue(torch.equal(hard[info[hard,1]!=0],base[info[base,1]!=0]))
        self.assertGreater(int(flags[hard,0].sum()),2*int(flags[base,0].sum()))
        for rec in range(5):
            self.assertTrue(((info[hard,1]==rec).sum(1)==20).all())

    def test_negative_and_positive_choices(self):
        z=torch.randn(3,256,dtype=torch.complex64)
        atoms=torch.randn(3,17,256,dtype=torch.complex64)
        scores=torch.zeros(5,3,17,4,2)
        scores[...,1]=1.
        scores[:,:,1,0,0]=.8
        scores[:,:,2,2,0]=.5
        w=r.choose("PRR6",z,atoms,scores)[1]
        v=r.choose("PRR7",z,atoms,scores)[1]
        self.assertFalse((w<0).any())
        self.assertTrue((w[:,2]>0).all())
        self.assertFalse((v>0).any())
        self.assertTrue((v[:,1]<0).all())
        for i in range(6):
            out=r.choose(r.ARMS[i],z,atoms,scores)[0]
            torch.testing.assert_close(out,r.m.choose(r.m.ARMS[i],z,atoms,scores)[0])

    def test_rank_gradients_and_ties(self):
        obs=torch.zeros(5,22,4)
        extra=torch.zeros(5,68,4)
        extra[0,3,0]=1
        obs[1,0,0]=1
        rx=torch.arange(5)
        logits=torch.zeros(5,5,17,4,5,requires_grad=True)
        loss=r.ranking(logits,obs,extra,rx)
        g=torch.autograd.grad(loss.sum(),logits)[0]
        self.assertFalse(g[rx,rx].any())
        self.assertFalse(g[:,2:].any())
        self.assertTrue((g[1:,0,1,0,1]<0).all())
        self.assertTrue((g[2:,1,1,0,1]>0).all())
        self.assertTrue(torch.isfinite(g).all())

    def test_metadata_and_ownership(self):
        for i,k in enumerate(r.ARMS):
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(r.group(k)[i%8],k)
            for s in ("wisig","lora"):
                d=r.metadata(s,k)
                self.assertEqual(d["rank"],i>=16)
                self.assertEqual(d["hard"],i%16>=8)
                self.assertEqual(d["updates"],2400 if i%8==0 else 0)
                self.assertTrue(d["bank"].endswith(r.original.RUN+"/"+s))
        for args in (("train","wisig","PRR1"),("predict","both","PRR0"),
                     ("score","lora","PRR0"),("train","wisig","SIR0")):
            with self.assertRaises(ValueError):
                r.run(*args)
