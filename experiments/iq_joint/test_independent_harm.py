import unittest
from unittest.mock import patch
import torch
import independent_harm as h
from independent_harm_run import metadata,run,clip
from panel import SCREEN_ARMS
from predict import modes


class IndependentTests(unittest.TestCase):
    def test_pair_reversal_and_reference_independence(self):
        torch.manual_seed(10)
        model=h.Comparator(True).eval()
        x=torch.randn(4,h.N,h.FEATURES)
        ref=torch.tensor([[3,5],[4,8],[5,1],[8,3]])
        iq=torch.randn(4,2048)
        a=model(x,ref,iq)
        b=model(x,ref.flip(1),iq)
        torch.testing.assert_close(a,b.flip(2))
        torch.testing.assert_close(a[:,:1],model(x[:1],ref[:1],iq[:1]),atol=1.e-5,rtol=2.e-4)
        for j,(p,q) in enumerate(ref.tolist()):
            torch.testing.assert_close(a[:,j,0,q,0],a[:,j,1,p,0])
            torch.testing.assert_close(a[:,j,0,q,1:6],-a[:,j,1,p,1:6])
            score=h.scores(a)
            torch.testing.assert_close(score[:,j,0,q],-score[:,j,1,p])

    def test_no_tower_or_receiver_leak(self):
        torch.manual_seed(42)
        for enabled in (False,True):
            model=h.Comparator(enabled)
            x=torch.randn(100,h.N,h.FEATURES)
            ref=torch.randint(0,21,(100,2))
            iq=torch.randn(100,2048)
            raw=model(x,ref,iq)
            target=torch.randn(100,h.N,11)
            target[...,0]=(target[...,0]>0).float()
            rx=torch.arange(100)%h.FOLDS
            a,b,_=h.loss_terms(raw,target,ref,rx,torch.ones(100))
            g=torch.autograd.grad(a.sum(),raw,retain_graph=True)[0]
            v=torch.autograd.grad(b.sum(),raw,retain_graph=True)[0]
            self.assertEqual(int(g[...,6:].count_nonzero()),0)
            self.assertEqual(int(v[...,:6].count_nonzero()),0)
            self.assertEqual(int((g+v)[rx,torch.arange(100)].count_nonzero()),0)
            self.assertGreater(float(v.abs().sum()),0.)
            self.assertGreater(float(g.abs().sum()),0.)
            (a.sum()+b.sum()).backward()
            for p in model.protector.parameters():
                p.grad.mul_(1e5)
            clip(model)
            for net in (model.opportunity,model.protector):
                norms=sum(p.grad.flatten(1).square().sum(1) for p in net.parameters()).sqrt()
                self.assertTrue((norms<=1.0001).all())
                self.assertEqual(bool(net.encoder.patch[0].weight.grad.count_nonzero()),enabled)

    def test_veto_keeps_original_instead_of_replacing_proposal(self):
        a=torch.zeros(5,3,2,h.N)
        b=a.clone()
        a[...,25]=.5
        a[...,13]=.2
        b[...,25]=-.1
        b[...,13]=.2
        b[:,0,:,25]=.3
        a[:,2]=0
        v=torch.cat((a,b),3)
        anchor=torch.tensor([[7,13],[7,13],[7,13]])
        self.assertEqual(h.select(v,anchor,0,"gain").tolist(),[25,25,7])
        self.assertEqual(h.select(v,anchor,0,"veto").tolist(),[25,7,7])
        self.assertEqual(h.select(v,anchor,0,"rerank").tolist(),[25,13,7])
        self.assertEqual(h.select(v,anchor,0,"legacy").tolist(),[13,13,7])
        self.assertEqual(h.select(v,anchor,0,"new").tolist(),[25,7,7])
        self.assertEqual(h.select(v,anchor,0,"other").tolist(),[13,13,7])
        with self.assertRaises(ValueError):
            h.select(v,anchor,0,"unchecked")

    def test_probability_correction_and_zero_choice(self):
        raw=torch.zeros(5,1,2,h.N,8)
        f,l,r=h.probabilities(raw)
        torch.testing.assert_close(f,l)
        torch.testing.assert_close(l,r)
        self.assertAlmostEqual(float(r[0,0,0,0]),.5/(1+h.av.BOOST),places=6)
        model=h.Recovery("DHP1",256)
        scores=torch.zeros(5,1,2,2*h.N+1)
        scores[...,-1]=3
        scores[...,0]=1.
        scores[...,h.N]=1.
        z=torch.ones(1,256,dtype=torch.complex64)
        d=torch.ones(1,60,256,dtype=z.dtype)
        with patch.object(model,"proposals",return_value=(z,d,scores)):
            torch.testing.assert_close(model(z),z)

    def test_side_contract_and_owner(self):
        self.assertEqual(sum((h.group(k) for k in h.ARMS[::12]),()),h.ARMS)
        for i,k in enumerate(h.ARMS):
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in ("wisig","lora"):
                m=metadata(side,k)
                self.assertEqual(m["updates"],4800 if h.first(k)==k else 0)
                self.assertEqual(m["reference"],"AVP14" if i%12<6 else "SRK1")
                self.assertFalse(m["U_label_reads"] or m["target_reads"] or m["f_updated"])
                self.assertTrue(all("/"+side+"/" in (p+"/") for p in m["sources"]+[m["bank"],m["context_bank"]]))
        for case in (("smoke","mixed",None),("score","lora","DHP0"),("shard0","wisig",None),
                     ("train","wisig","DHP1"),("predict","lora","RAC0")):
            with self.assertRaises(ValueError):
                run(*case)
