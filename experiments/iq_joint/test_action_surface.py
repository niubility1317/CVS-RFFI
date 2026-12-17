import unittest
import torch
from action_surface import ARMS,FEATURES,Surface,SurfaceInverse,chart,grid,move,objective
from action_surface_run import coverage,metadata,risks,run,clip_folds
from band_space import spectral,waveform
from panel import SCREEN_ARMS
from predict import modes


class CostTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(68)

    def test_replay_coverage(self):
        ids=torch.cat((torch.arange(200),torch.arange(7000,7600))).repeat_interleave(25)
        rx=torch.arange(5).repeat_interleave(4000)
        code=torch.arange(25).repeat(800)
        scene=torch.tensor([0,3,1,4,2,5]*2+[2,2,5,5,5,5]+[0,3,1,4,2,5,-1]).repeat(800)
        meta=torch.stack((ids,rx,code,scene),1)
        self.assertEqual(coverage("lora",meta)["U"]["corrupt"],86400)
        with self.assertRaises(ValueError):
            coverage("wisig",meta[:-1])
        meta[1]=meta[0]
        with self.assertRaises(ValueError):
            coverage("lora",meta)

    def test_isolated_receiver_and_teacher(self):
        net=Surface("QS5")
        x=torch.randn(20,16,FEATURES)
        groups=torch.arange(5).repeat_interleave(4)
        target=[torch.rand(20,m,n) for m,n in [(16,9),(1,9),(1,9),(16,1),(16,1)]]
        def grad():
            net.zero_grad(set_to_none=True)
            loss=objective(net,net(x),target,groups)
            loss.backward()
            clip_folds(net,.0001)
            return torch.cat([p.grad.flatten(1) for p in net.parameters()],1)
        before=grad()
        x[:4]*=4
        target[2][:4]*=5
        after=grad()
        torch.testing.assert_close(before[0],after[0],rtol=0,atol=0)
        self.assertGreater(float((before[1:]-after[1:]).abs().sum()),0.)
        for key in ARMS[::2]:
            model=Surface(key)
            out=model(x)
            v=objective(model,out,target,groups)
            target[2].normal_()
            torch.testing.assert_close(objective(model,out,target,groups),v)
            if model.tied:
                a,b=model.choose(out).unbind(-1)
                torch.testing.assert_close(a,b)

    def test_only_matched_deployment(self):
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                m=metadata(side,key)
                self.assertIn("/"+side+"/PM0/",m["parent"])
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
        with self.assertRaises(ValueError):
            metadata("wisig","BS3")
        with self.assertRaises(ValueError):
            run("score","lora","QS7")

    def test_endpoints_teacher_targets_and_tracing(self):
        for n,side in ((256,"wisig"),(8192,"lora")):
            m=SurfaceInverse("QS7",n).eval()
            self.assertTrue(all(not p.requires_grad for p in m.prior.parameters()))
            for part in (m.prior.cycle,m.prior.modes):
                part.basis.copy_(torch.randn_like(part.basis)/n**.5)
            m.prior.coef.normal_(std=.1)
            x=torch.randn(2,n,dtype=torch.complex64)
            def read(z):
                return z.real[:,:5],z.imag[:,:9]
            with torch.no_grad():
                a,z,frame,features=chart(m.prior,x)
                self.assertEqual(tuple(features.shape),(2,16,FEATURES))
                for j,goal in ((0,a),(-1,z)):
                    y=waveform(move(frame,grid()[j].view(1,1,2)))
                    torch.testing.assert_close(y,goal,rtol=2.e-4,atol=4.e-5)
                labels=risks(side,a,frame,a,x-a,*read(a),read)
                self.assertEqual(labels[0].shape,(2,16,9))
                self.assertEqual(labels[2].shape,(2,1,9))
                self.assertLess(float(labels[2][...,0].max()),.0002)
                self.assertTrue(all(t.isfinite().all() for t in labels))
                ref=m(x)
                graph=torch.jit.freeze(torch.jit.trace(m,x[:1],check_trace=False))
                torch.testing.assert_close(graph(x[1:]),ref[1:],atol=2.e-5,rtol=1.e-4)
