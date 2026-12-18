import unittest
import torch
import feature_rank as f
import relative_action as prev
from feature_rank_run import run,metadata,old
from direction_student import Analysis
from panel import SCREEN_ARMS
from predict import modes


class FeatureTests(unittest.TestCase):
    def test_branch_channel_and_exact_reference(self):
        x=torch.zeros(2,61,11)
        x[:,6,2]=.2
        x[:,3,3]=.3
        x[:,4,1]=1
        refs=torch.tensor([[0,6],[3,6]])
        a=f.supervision(x,refs,"joint")
        b=f.supervision(x,refs,"sequence")
        self.assertEqual(float(a[0,0,6]),1.)
        self.assertEqual(float(b[0,0,3]),1.)
        self.assertEqual(float(a[1,1,6]),0.)
        self.assertEqual(float(b[1,0,6]),-1.)
        self.assertEqual(float(a[0,0,4]),0.)
        with self.assertRaises(ValueError):
            f.supervision(x,refs,"unknown")

    def test_same_action_support_and_abstention(self):
        ref=torch.tensor([[3,9],[8,2]])
        score=torch.zeros(5,2,2,122)
        score[...,10]=.9
        score[...,61+9]=.8
        self.assertEqual(f.select(score,ref,0,"effect").tolist(),[10,10])
        self.assertEqual(f.select(score,ref,0,"feature").tolist(),[9,9])
        self.assertEqual(f.select(score,ref,0,"both").tolist(),[3,8])
        score[...,9]=.5
        self.assertEqual(f.select(score,ref,0,"both").tolist(),[9,9])
        self.assertEqual(f.select(score,ref,0,"other").tolist(),[9,8])

    def test_standalone_forward_uses_feature_policy(self):
        from unittest.mock import patch
        model=f.Recovery("AFC1",256)
        v=torch.zeros(5,1,2,123)
        v[...,61+2]=.9
        z=torch.ones(1,256,dtype=torch.complex64)
        step=torch.zeros(1,60,256,dtype=z.dtype)
        step[:,1]=2
        with patch.object(model,"proposals",return_value=(z,step,v)):
            torch.testing.assert_close(model(z),3*z)

    def test_waveform_and_disable(self):
        y=torch.randn(3,256,dtype=torch.complex64)
        v=f.waveform(Analysis(256),y,y.conj_physical())
        self.assertEqual(v.shape,(3,2048))
        torch.testing.assert_close(v[:1],f.waveform(Analysis(256),y[:1],y[:1].conj_physical()))
        x=torch.randn(3,61,prev.FEATURES)
        ref=torch.randint(0,21,(3,2))
        net=f.Comparator(False)
        a=net(x,ref,v)
        torch.testing.assert_close(a,net(x,ref,v+2))
        net.eval()
        torch.testing.assert_close(a,net(x,ref,None))
        net.signal=True
        self.assertGreater(float((net(x,ref,v)-a).abs().sum()),0.)
        torch.testing.assert_close(net(x[:1],ref[:1],v[:1]),net(x,ref,v)[:,:1],atol=1e-5,rtol=1e-4)

    def test_gradient_mask_and_clip(self):
        for active in (False,True):
            x=torch.randn(100,61,prev.FEATURES)
            iq=torch.randn(100,2048)
            t=torch.randn(100,61,11)
            t[:,:,0]=(t[:,:,0]>0).float()
            ref=torch.randint(0,21,(100,2))
            net=f.Comparator(active)
            raw=net(x,ref,iq)
            raw.retain_grad()
            rx=torch.arange(100)%5
            loss,stats=f.objective(raw,t,ref,rx,torch.ones(100),"sequence")
            loss.backward()
            old.clip_folds(net)
            self.assertTrue(stats.isfinite().all())
            self.assertEqual(int(raw.grad[rx,torch.arange(100)].count_nonzero()),0)
            self.assertGreater(float(raw.grad[...,4].abs().sum()),0.)
            self.assertEqual(bool(net.cond[0].weight.grad.count_nonzero()),active)

    def test_owner_and_source(self):
        self.assertEqual(sum((f.group(k) for k in f.ARMS[::8]),()),f.ARMS)
        for key in f.ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                m=metadata(side,key)
                self.assertEqual(m["updates"],4800 if f.first(key)==key else 0)
                self.assertEqual(m["bank"],(old.b.RUNS/old.RUN/side).as_posix())
                self.assertTrue(all("/"+side+"/" in a for a in m["sources"]))
                self.assertFalse(m["U_label_reads"] or m["f_updated"] or m["target_reads"])
        for args in (("score","lora","AFC0"),("train","wisig","AFC1"),
                     ("smoke","mixed",None),("shard4","lora",None),("predict","wisig","RAC8")):
            with self.assertRaises(ValueError):
                run(*args)
