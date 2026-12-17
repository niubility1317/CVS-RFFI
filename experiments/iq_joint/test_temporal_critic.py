import unittest
import torch

from panel import SCREEN_ARMS
from predict import modes
from temporal_critic import (ARMS,Critic,CriticInverse,teacher_effect,design,origin,temporal)
from temporal_critic_run import metadata,run
from repeated_benefit import loss_fn
from supported_repair import ValueHead
from risk_field_run import clip_folds
from export_shared import Chart,Solve


class CriticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(72)

    def test_signed_flip_reward(self):
        clean=torch.tensor([[8.,-8.],[-8.,8.]])
        p=torch.stack((-clean,clean,-clean),1)
        gain=teacher_effect(p,clean)
        self.assertTrue((gain[...,0]>.99).all())
        self.assertEqual(int(gain[...,1].count_nonzero()),0)
        self.assertTrue((teacher_effect(-p,clean)[...,0]<-.99).all())

    def test_reused_value_and_eligibility(self):
        x=torch.randn(5,16,24)
        first=ValueHead("PV1")
        for k in ("TC1","TC2","TC3"):
            model=Critic(k)
            model.load_state_dict(first.state_dict())
            out=model(x)
            for a,b in zip(out,first(x),strict=True):
                torch.testing.assert_close(a,b)
            good,bad,support=out
            forced=model.decide(out,True)
            out=(good,bad,torch.full_like(support,torch.log(torch.tensor(3.)).item()))
            torch.testing.assert_close(model.decide(out),forced*{"TC1":1.,"TC2":.5,"TC3":.75}[k])

    def test_temporal_information_and_fold_isolation(self):
        theta=torch.randn(10,1,16,16,dtype=torch.complex64)
        scale=torch.rand(10,1,16,1)
        frame=(theta,theta*.9,scale,scale)
        f=torch.randn(10,16,24)
        x=temporal(frame,f)
        self.assertEqual(x.shape,(10,16,54))
        shifted=temporal((1j*theta,1j*.9*theta,scale,scale),f)
        self.assertGreater(float((x-shifted).abs().max()),.1)
        head=Critic("TC9")
        gain=torch.randn(10,1,8)
        valid=torch.ones(10,1,1)
        rx=torch.arange(5).repeat_interleave(2)
        def grad():
            head.zero_grad(set_to_none=True)
            loss_fn(head(x),gain,valid,rx).backward()
            clip_folds(head,.0001)
            return torch.cat([p.grad.flatten(1) for p in head.parameters()],1)
        a=grad()
        x[:2]*=2
        b=grad()
        torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
        self.assertGreater(float((a[1:]-b[1:]).abs().sum()),0.)

    def test_matching_seed_and_side(self):
        self.assertEqual([k for k in ARMS if origin(k)==k],["TC3","TC6","TC9"])
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for s in ("lora","wisig"):
                m=metadata(s,k)
                self.assertIn("/"+s+"/"+origin(k)+"/",m["fit_source"])
                self.assertEqual(m["updates"],0 if m["reused"] else 1200)
                self.assertEqual(m["seed"],2026121901)
                self.assertFalse(m["f_updated"] or m["U_label_reads"] or m["target_reads"])
        with self.assertRaises(ValueError):
            run("score","lora","TC3")
        with self.assertRaises(ValueError):
            design("TC0")

    def test_standalone_split_graph(self):
        for n,k in ((256,"TC1"),(8192,"TC11")):
            m=CriticInverse(k,n).eval()
            for part in (m.prior.cycle,m.prior.modes):
                part.basis.copy_(torch.randn_like(part.basis)/n**.5)
            m.prior.coef.normal_(std=.1)
            x=torch.randn(2,n,dtype=torch.complex64)
            with torch.no_grad():
                front=Chart(m.prior).eval()
                example=front(x[:1])
                late=torch.jit.freeze(torch.jit.trace(Solve(m.value).eval(),example,check_trace=False))
                one=late(*front(x[1:]))
                torch.testing.assert_close(one,m(x)[1:],atol=2.e-5,rtol=1.e-4)
