import unittest
import torch
from relative_action import (N,FEATURES,ARMS,Comparator,base,first,group,select,config,
                             fit_loss,relative,references,features,choose)
from relative_action_run import metadata,run,replay,paired_order,clip_folds
from panel import SCREEN_ARMS
from predict import modes


class RelativeTests(unittest.TestCase):
    def test_reference_indices_and_tied_hold(self):
        a=torch.zeros(5,4,20)
        s=torch.zeros_like(a)
        a[:,0,5]=.1
        s[:,0,9]=.2
        s[:,1,0]=.1
        s[:,1,1]=.1
        ref=references(a,s)
        self.assertEqual(ref.tolist(),[[6,10],[0,0],[0,0],[0,0]])
        v=torch.zeros(5,4,2,N)
        for rule in ("strict","all","other","new"):
            torch.testing.assert_close(select(v,ref,0,rule),ref[:,0])
        v[:,:,0,10]=1
        v[:,:,0,22]=2
        v[:,:,0,6]=3
        self.assertEqual(int(select(v,ref,0,"other")[0]),10)
        self.assertEqual(int(select(v,ref,0,"new")[0]),22)
        self.assertEqual(int(select(v,ref,0,"all")[0]),22)
        v[0,0,0,22]=-1
        self.assertEqual(int(select(v,ref,0,"strict")[0]),10)
        v.fill_(-1.)
        v[:,0,0,0]=.05
        self.assertEqual(int(select(v,ref,0,"all")[0]),0)

    def test_anchor_signs_are_relative(self):
        t=torch.zeros(2,N,11)
        t[:,3,0]=1
        t[:,0,0]=1
        refs=torch.tensor([[3,1],[1,3]])
        u=relative(t,refs)
        self.assertEqual(u[0,:,1,0].tolist(),[-1.,0.])
        self.assertEqual(u[1,:,0,0].tolist(),[1.,0.])
        self.assertEqual(int(u.gather(2,refs[:,:,None,None].expand(-1,-1,1,11)).count_nonzero()),0)

    def test_fold_gradients_and_auxiliaries(self):
        x=torch.randn(5,100,2,N,13,requires_grad=True)
        t=torch.randn(100,N,11)
        t[...,0]=(t[...,0]>0).float()
        ref=torch.randint(0,21,(100,2))
        rx=torch.arange(100)%5
        for guide in [True,False]:
            loss,_=fit_loss(x,t,ref,rx,torch.ones(100),guide)
            g=torch.autograd.grad(loss,x)[0]
            self.assertTrue(g.isfinite().all())
            self.assertEqual(int(g[rx,torch.arange(100)].count_nonzero()),0)
            self.assertEqual(bool(g[...,4:].count_nonzero()),guide)
            self.assertGreater(float(g.abs().sum()),0)

    def test_paired_replay_strata_and_counts(self):
        ix=torch.arange(400).repeat_interleave(25)
        code=torch.arange(25).repeat(400)
        info=torch.stack((ix,ix//80,code,torch.where(code==24,-1,code%6)),1)
        gen=torch.Generator().manual_seed(67)
        order=paired_order(info,gen)
        hit=torch.zeros(10000,N,dtype=torch.bool)
        hit[(ix%3==0)&(code<6),23]=True
        hit[(ix%3==0)&(code>=18)&(code<24),0]=True
        anchors=torch.zeros((10000,2),dtype=torch.long)
        for hard in (False,True):
            extra,weight,counts=replay(info,hit,anchors,order,gen,hard)
            torch.testing.assert_close(info[extra,1],info[order,1])
            self.assertTrue((weight>0).all())
            torch.testing.assert_close(weight[:,:24],weight[:,24:48])
            torch.testing.assert_close(info[extra[:,:24]]+torch.tensor([0,0,18,0]),info[extra[:,24:48]])
            self.assertEqual(int(counts[4]),6*134)
            if hard:
                self.assertGreater(counts[0],counts[3])
            else:
                torch.testing.assert_close(weight,torch.ones_like(weight))
        bad=order.clone()
        bad[0,0]=order[0,1]
        with self.assertRaises(ValueError):
            replay(info,hit,anchors,bad,gen,True)

    def test_single_packet_independence(self):
        z=torch.randn(3,256,dtype=torch.complex64)
        m=torch.randn(3,60,256,dtype=torch.complex64)
        raw=torch.randn(3,60,base.FEATURES)
        a=torch.randn(5,3,20)
        ref=references(a,a)
        x=features(z,m,raw,a,a)
        self.assertEqual(tuple(x.shape),(3,N,FEATURES))
        one=features(z[:1],m[:1],raw[:1],a[:,:1],a[:,:1])
        torch.testing.assert_close(one,x[:1])
        net=Comparator()
        torch.testing.assert_close(net(x,ref)[:,:1],net(one,ref[:1]),atol=1.e-5,rtol=1.e-4)

    def test_side_contract_and_owner(self):
        self.assertEqual(sum((group(k) for k in ARMS[::8]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in ("wisig","lora"):
                meta=metadata(side,k)
                self.assertEqual(meta["updates"],4800 if first(k)==k else 0)
                self.assertFalse(meta["U_label_reads"] or meta["target_reads"] or meta["f_updated"])
                self.assertEqual(meta["reader_seed"],2026092701 if side=="wisig" else 2026092702)
                self.assertTrue(all("/"+side+"/" in path for path in meta["sources"]))
                self.assertEqual(len(meta["sources"]),12)
        for args in (("score","lora","RAC8"),("smoke","mixed",None),("shard4","wisig",None),
                     ("train","lora","RAC2"),("predict","wisig","STC8")):
            with self.assertRaises(ValueError):
                run(*args)
