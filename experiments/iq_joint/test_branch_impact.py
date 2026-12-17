import unittest
from types import SimpleNamespace
import torch
import bindings as b
from branch_impact import (Impact,ARMS,COUNT,features,group,decision,blend,loss_function)
from branch_impact_run import metadata,run,coverage,intervention,SEQ
from panel import SCREEN_ARMS
from predict import modes


class BranchImpact(unittest.TestCase):
    def test_bidirectional_effects(self):
        # A linear classifier and a single changed branch isolate both signs.
        def read(x):
            return torch.stack((x[:,0],-x[:,0]),1)
        reader=SimpleNamespace(r=SimpleNamespace(classify_features=read))
        em=torch.zeros(2,13,6,7,160)
        em[:,1:,:,SEQ,0]=.2
        em[1,1:,:,SEQ,0]=-.2
        joint=em[:,:,:,SEQ].mean(2)
        logits=read(joint.flatten(0,1)).reshape(2,13,2)
        clean=(torch.tensor([[3.,0.],[3.,0.]]),None,em[:,1])
        actual=intervention(reader,clean,logits,joint,em)
        self.assertTrue((actual[0,:,0,:2]>0).all())
        self.assertTrue((actual[1,:,0,:2]<0).all())
        torch.testing.assert_close(actual[...,0],actual[...,1])
        self.assertEqual(float(actual[:,:,1:,:2].abs().sum()),0.)

    def test_no_batch_or_candidate_order_dependence(self):
        net=Impact()
        for n in b.N.values():
            y,z=torch.randn(2,2,n,dtype=torch.complex64)
            candidates=torch.randn(2,COUNT,n,dtype=y.dtype)
            candidates[:,0]=z
            x=features(y,z,candidates)
            self.assertEqual(x.shape,(2,COUNT,16,22))
            score=net(x)[0]
            self.assertTrue((score[:,:,0]==0).all())
            torch.testing.assert_close(score[:,:1],net(features(y[:1],z[:1],candidates[:1]))[0])
            torch.testing.assert_close(score.flip(2),net(x.flip(1))[0])

    def test_new_rules_and_abstention(self):
        z=torch.randn(4,256,dtype=torch.complex64)
        c=torch.randn(4,12,256,dtype=z.dtype)
        score=torch.zeros(5,4,12)
        for i,key in enumerate(ARMS):
            w=decision(key,score)
            torch.testing.assert_close(w.sum(1),torch.ones(4))
            expected=z if i<12 and i%3==0 else c[:,-1]
            self.assertTrue(torch.equal(blend(z,c,w),expected))
        score[:,:,3]=1.
        score[2,:,3]=-1.
        self.assertTrue((decision(ARMS[1],score)[:,-1]==1).all())
        score[2,:,3]=.2
        self.assertTrue((decision(ARMS[1],score)[:,4]==1).all())

    def test_excluded_fold_gradient_and_ablation(self):
        x=torch.randn(10,12,16,22)
        x[...,21]=1.
        rx=torch.zeros(10,dtype=torch.long)
        branch=torch.randn(10,12,4,3)
        noise=torch.rand(10,16)
        gain=torch.randn(10,12)
        for k in ARMS[:12:3]:
            net=Impact()
            out=net(x)
            loss=loss_function(k,out,gain,branch,noise,rx)
            if k==ARMS[0]:
                self.assertEqual(float(loss),float(loss_function(k,out,gain,branch*7,noise,rx)))
            loss.backward()
            for p in net.parameters():
                self.assertTrue(p.grad.isfinite().all())
                self.assertEqual(float(p.grad[0].abs().sum()),0.)
            self.assertGreater(float(net.effect[0].weight.grad[1:].abs().sum()),0.)

    def test_source_roles_and_duplicates(self):
        ids=torch.arange(1600)+b.ROLES["lora"][0]
        code=torch.arange(25).repeat(1600)
        scene=torch.tensor([0,1,2,3,4,5]*2+[2,2,5,5,5,5]+[0,1,2,3,4,5,-1]).repeat(1600)
        info=torch.stack((ids.repeat_interleave(25),torch.arange(5).repeat_interleave(8000),code,scene),1)
        self.assertEqual(coverage("lora",info)["U"]["unique"],38400)
        with self.assertRaises(ValueError):
            coverage("wisig",info)
        info[0]=info[1]
        with self.assertRaises(ValueError):
            coverage("lora",info)

    def test_protocol(self):
        self.assertEqual(sum((group(k) for k in ARMS[:12:3]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=[metadata(s,k) for s in b.SIDES]
            for f in ("source","parent","sources","reader_seed","bank"):
                self.assertNotEqual(a[f],c[f])
        for args in (("score","lora",ARMS[0]),("train","wisig","MTW0"),
                     ("predict","lora",ARMS[-1]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
        with self.assertRaises(ValueError):
            b.roles("wisig","U_s",labels=True)
        with self.assertRaises(ValueError):
            b.roles("lora","V")
