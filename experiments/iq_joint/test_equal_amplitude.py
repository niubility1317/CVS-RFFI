import unittest
import torch
import equal_amplitude_run as q
from predict import modes


class EqualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.z=torch.randn(5,256,dtype=torch.complex64)
        self.y=self.z+.8*torch.randn_like(self.z)
        self.waves,_=q.model.transplant(self.y,self.z)
        self.scores=torch.zeros(5,5,21,2)
        self.scores[...,1]=1.
        self.scores[:,:3,6:10,0]=torch.tensor([.4,.7,.2,.1])
        self.scores[:,1:4,14:17,0]=torch.tensor([.5,.2,.9])
        self.inputs=self.z,self.waves,self.scores

    def test_crossed_arms_and_length(self):
        single=q.model.choose("NDT14",*self.inputs)[0]-self.z
        fused=q.model.choose("NDT15",*self.inputs)[0]-self.z
        for i,k in enumerate(q.ARMS[12:18]):
            out,stats=q.choose(k,*self.inputs)
            target=single if i==1 else fused
            torch.testing.assert_close(q.length(out-self.z),q.length(target),atol=3.e-6,rtol=1.e-5)
            self.assertTrue(torch.equal(self.z[4],out[4]))
            self.assertEqual(int(stats[:,4].sum()),0)
            self.assertEqual(int(stats[:,3].sum()),2)
            if i<2:
                delta=out-self.z
                orig=single if i==0 else fused
                torch.testing.assert_close(delta*q.length(orig)[:,None],orig*q.length(delta)[:,None],
                                           atol=2.e-6,rtol=1.e-5)
            if i>=4:
                torch.testing.assert_close((out-self.z)[[0,3]],fused[[0,3]],atol=2.e-6,rtol=1.e-5)

    def test_degenerate_directions_reported(self):
        absent=torch.zeros_like(self.z)
        out,fallback=q.matched(absent,self.z)
        self.assertTrue(fallback.all())
        self.assertTrue(torch.equal(out,self.z))
        nochange,fallback=q.matched(self.z,absent)
        self.assertFalse(fallback.any())
        self.assertTrue(torch.equal(nochange,absent))

    def test_owner_and_no_refit(self):
        for i,key in enumerate(q.ARMS):
            self.assertEqual(modes(key),["raw","restored"])
            self.assertEqual(q.origin(key),"NDT"+str(i//6*6))
            for side in ("wisig","lora"):
                meta=q.metadata(side,key)
                self.assertEqual(meta["updates"],0)
                self.assertTrue(meta["sources"][-1].endswith("/"+side+"/"+q.origin(key)+"/final.pt"))
        for args in (("train","wisig","EQA0"),("predict","lora","EQA1"),
                     ("bind","multi","EQA0"),("score","lora","EQA0")):
            with self.assertRaises(ValueError):
                q.run(*args)
