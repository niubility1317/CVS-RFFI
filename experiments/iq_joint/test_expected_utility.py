import unittest
import torch
from expected_utility_run import ARMS,original,group,first,metadata,expectation,objective,selection,run,old
from panel import SCREEN_ARMS
from predict import modes


class ExpectedTests(unittest.TestCase):
    def test_only_correct_or_harm_affects_reward(self):
        scores=torch.zeros(1,3,61,requires_grad=True)
        gains=torch.zeros(3,61)
        gains[0,4]=1.
        gains[1,5]=-1.
        value=expectation(scores,gains)
        torch.testing.assert_close(value,torch.tensor([[-1./61,1./61,0.]]))
        g=torch.autograd.grad(value.sum(),scores)[0]
        self.assertLess(float(g[0,0,4]),0.)
        self.assertGreater(float(g[0,1,5]),0.)
        torch.testing.assert_close(g[0,0,4],-g[0,1,5])
        self.assertEqual(float(g[0,2].abs().sum()),0.)

    def test_balanced_and_plain_exclude_receiver_and_ties(self):
        x=torch.randn(5,100,60,4,requires_grad=True)
        prior=torch.arange(100)%2==1
        rx=torch.arange(100)%5
        t=torch.zeros(100,60,2)
        t[1:,2,0]=1+prior[1:].float()
        label=torch.arange(100)%6
        for key in ARMS[::8]:
            cfg=old.config(original(key))
            val=selection(x,t,prior,rx,label,cfg)
            g=torch.autograd.grad(val,x)[0]
            self.assertEqual(int(g[rx,torch.arange(100)].count_nonzero()),0)
            self.assertEqual(int(g[:,0].count_nonzero()),0)
            self.assertTrue(g.isfinite().all())
            self.assertGreater(float(g.abs().sum()),0.)
            loss,_=objective(x,t,prior,rx,label,cfg)
            self.assertTrue(loss.isfinite())
            self.assertEqual(float(selection(x,t*0,prior,rx,label,cfg)),0.)

    def test_owner_separation_and_unchanged_control(self):
        self.assertEqual(sum((group(k) for k in ARMS[::8]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(tuple(original(r) for r in group(k)),old.group(original(k)))
            for side in ("wisig","lora"):
                m=metadata(side,k)
                self.assertEqual(m["origin"],first(k))
                self.assertEqual(m["bank"],(old.b.RUNS/old.RUN/side).as_posix())
                self.assertEqual(m["updates"],4800 if first(k)==k else 0)
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
                self.assertTrue(all("/"+side+"/" in f for f in m["sources"]))
        for stage,s,key in (("train","lora","EVC1"),("predict","lora","STC0"),
                            ("score","lora","EVC0"),("shard0","wisig",None),
                            ("smoke","unknown",None)):
            with self.assertRaises(ValueError):
                run(stage,s,key)
