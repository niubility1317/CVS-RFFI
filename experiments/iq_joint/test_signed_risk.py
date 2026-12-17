import math
import unittest
import torch
import bindings as b
from action_value import BOOST,ACTIONS,FEATURES,FOLDS
from signed_risk import (ARMS,Risk,first,group,config,objective,probabilities,decision,adjust,
                         calibrator,fit_curve)
from signed_risk_run import metadata,run,disjoint_curves
from panel import SCREEN_ARMS
from predict import modes


class SignTests(unittest.TestCase):
    def test_conditioning_and_unweighting(self):
        s=torch.tensor([[math.log(3),math.log(BOOST),math.log(BOOST/3),0.]])
        fixed,harmed=probabilities(s,True)
        self.assertAlmostEqual(float(fixed),.375,places=6)
        self.assertAlmostEqual(float(harmed),.0625,places=6)

    def test_signed_conflict_and_zero_option(self):
        scores=torch.zeros(5,3,ACTIONS)
        scores[:,0,0]=.1
        scores[:,0,2]=torch.tensor([.25,.25,.25,0.,0.])
        scores[:,1,0]=.2
        scores[:,1,2]=.05
        self.assertEqual(float(decision(scores,False)[0,0]),1.)
        self.assertEqual(float(decision(scores,True)[0].sum()),0.)
        self.assertEqual(float(decision(scores,True)[1,0]),1.)
        self.assertEqual(float(decision(scores,True)[2].sum()),0.)

    def test_held_fold_and_attribution(self):
        rx=torch.arange(100)%5
        rx[24:48]=rx[:24]
        prior=rx%2==0
        target=torch.empty(100,20,2).uniform_(-1,1)
        target[:,:,0]=torch.randint(2,(100,20))*(1+prior.long()[:,None])
        x=torch.randn(100,ACTIONS,FEATURES)
        for key in ARMS[::4]:
            model=Risk(key)
            logits=model(x)
            torch.testing.assert_close(model(x[:1]),logits[:,:1],atol=1.e-5,rtol=2.e-5)
            if model.factor:
                self.assertTrue(torch.equal(logits[...,0],logits[:,:,:1,0].expand_as(logits[...,0])))
            loss,_=objective(logits,target,prior,rx,config(key))
            self.assertTrue(loss.isfinite())
            grad=torch.autograd.grad(loss,logits)[0]
            for j in range(FOLDS):
                self.assertEqual(int(grad[j,rx==j].count_nonzero()),0)
                self.assertGreater(float(grad[j,rx!=j].norm()),0.)

    def test_calibration_monotone_and_packet_disjoint(self):
        torch.manual_seed(32)
        packet=torch.arange(100).repeat_interleave(2)
        split=packet%2
        scores=torch.randn(200,20)*.01
        observed=torch.randint(-1,2,(200,20)).float()
        table,first_results=disjoint_curves(scores,observed,split,packet)
        self.assertTrue((table[:,1:,1]>=table[:,:-1,1]).all())
        observed[split==0]*=-1
        _,changed=disjoint_curves(scores,observed,split,packet)
        torch.testing.assert_close(changed[split==0],first_results[split==0])
        self.assertGreater(float((changed[split==1]-first_results[split==1]).abs().sum()),0)
        with self.assertRaises(ValueError):
            disjoint_curves(scores,observed,torch.arange(200)%2,packet)

    def test_calibration_remains_sign_specific(self):
        scores=torch.linspace(-.1,.1,160)[:,None].expand(-1,ACTIONS)
        truth=torch.ones_like(scores)
        truth[:,::4]=-1
        table=calibrator(scores,truth)
        r=adjust(scores[None],table[None])[0]
        self.assertTrue((r[:,::4]<0).all() and (r[:,1::4]>0).all())
        with self.assertRaises(ValueError):
            fit_curve(scores[:2,0],truth[:2,0])

    def test_separation_and_owner(self):
        self.assertEqual(sum((group(k) for k in ARMS[::4]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for s in b.SIDES:
                m=metadata(s,k)
                self.assertEqual(m["origin"],first(k))
                self.assertEqual(m["updates"],4800 if k==first(k) else 0)
                self.assertFalse(m["f_updated"] or m["target_reads"] or m["U_label_reads"])
                self.assertTrue(all("/"+s+"/" in path+"/" for path in [m["bank"],*m["sources"]]))
        for case in (("smoke","target"),("score","lora",ARMS[0]),("train","wisig",ARMS[1]),
                     ("predict","wisig","AVP14")):
            with self.assertRaises(ValueError):
                run(*case)
