import unittest
import numpy as np
import torch

from packet_metric_run import subset
from panel import SCREEN_ARMS
from predict import modes
from risk_field import ARMS, RiskNet, RiskField, risk_loss, FEATURES, observations
from risk_field_run import draw_ids, run, metadata, risk_target, clip_folds


class FieldTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(65)

    def test_disjoint_training_groups(self):
        n,nl=27700,2800
        mates=np.arange(n)^1
        groups=(np.arange(n)//2)%5
        ids=draw_ids(groups,mates,nl)
        self.assertEqual(ids.shape,(4,5,40))
        self.assertEqual(len(np.unique(ids)),800)
        self.assertFalse(np.intersect1d(subset(nl,n),np.r_[ids.flatten(),mates[ids.flatten()]]).size)
        for i in range(5):
            self.assertTrue((groups[ids[:,i]]==i).all())
            self.assertEqual(int((ids[:,i]<nl).sum()),40)
        with self.assertRaises(ValueError):
            draw_ids(groups%4,mates,nl)

    def test_excluded_receiver_cannot_affect_fold(self):
        f=torch.randn(20,4,FEATURES)
        labels=torch.rand(20,4,5)
        rx=torch.arange(20)%5
        for arm in ("RF0","RF3","RF7"):
            net=RiskNet(arm)
            def gradients():
                net.zero_grad(set_to_none=True)
                (risk_loss(net,net(f),labels,rx)*1.e5).backward()
                norms=clip_folds(net)
                self.assertTrue((norms>1.).all())
                update=torch.cat([p.grad.flatten(1) for p in net.parameters()],1)
                torch.testing.assert_close(update.norm(dim=1),torch.ones(5))
                return update.clone()
            g=gradients()
            labels[rx==2,:,1]=1-labels[rx==2,:,1]
            other=gradients()
            torch.testing.assert_close(g[2],other[2])
            self.assertGreater(float((g[1]-other[1]).abs().sum()),0)

    def test_risk_sign_and_conservative_estimate(self):
        t=torch.tensor([[10.,-4.],[10.,-4.]])
        r=risk_target(t,t,torch.cat((t,t.flip(1))),torch.cat((t,t.flip(1))))
        self.assertTrue((r>0).all())
        model=RiskNet("RF7")
        pred=torch.zeros(5,2,4,5)
        pred[...,0]=.8
        pred[...,2]=-1
        size=torch.full((2,4),.03)
        low,_=model.rule(pred,size,torch.zeros_like(size))
        high,_=model.rule(pred,size,torch.ones_like(size))
        self.assertTrue((low<high).all())
        pred[...,1]=.15
        risky,_=model.rule(pred,size,torch.ones_like(size))
        self.assertTrue((risky<high).all())

    def test_single_packet_and_frozen_estimator(self):
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            self.assertFalse(metadata("wisig",key)["f_updated"])
        with self.assertRaises(ValueError):
            run("score","lora","RF7")
        with self.assertRaises(ValueError):
            RiskNet("PM0")
        for key,n in (("RF0",256),("RF7",8192)):
            model=RiskField(key,n).eval()
            self.assertTrue(all(not p.requires_grad for p in model.prior.parameters()))
            with torch.no_grad():
                model.prior.coef.normal_(std=.1)
                for part in (model.prior.cycle,model.prior.modes):
                    part.basis.copy_(torch.randn_like(part.basis)/n**.5)
                x=torch.randn(2,n,dtype=torch.complex64)
                ref,d,feat,_,_=observations(model.prior,x)
                self.assertEqual(feat.shape,(2,n//64,FEATURES))
                torch.testing.assert_close(ref+d,model.prior(x),atol=2.e-5,rtol=1.e-4)
                graph=torch.jit.freeze(torch.jit.trace(model,x[:1],check_trace=False))
                torch.testing.assert_close(graph(x[1:]),model(x)[1:],atol=2.e-5,rtol=1.e-4)
