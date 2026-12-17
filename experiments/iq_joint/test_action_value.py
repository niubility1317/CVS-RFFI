import unittest
import torch
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from action_value import (ARMS,ACTIONS,BOOST,FEATURES,Value,first,group,design,variations,
                          observations,objective,weights,utility,choose)
from action_value_run import classify,metadata,run


class ActionTests(unittest.TestCase):
    def test_directions_and_noop(self):
        x=torch.randn(3,8,256,dtype=torch.complex64)
        d=variations(x)
        self.assertEqual(d.shape,(3,ACTIONS,256))
        torch.testing.assert_close(d[:,2],(x[:,0]+x[:,1])*.5)
        torch.testing.assert_close(d[:,18],x.mean(1))
        torch.testing.assert_close(d[:,::4],-d[:,2::4])
        q=torch.zeros(5,3,ACTIONS)
        z=x[:,0]
        for k in ARMS:
            self.assertTrue(torch.equal(choose(k,z,d,q)[0],z))
        q[:,:,0]=3.
        q[:,:,2]=2.
        torch.testing.assert_close(choose(ARMS[0],z,d,q)[0],z+d[:,0])
        torch.testing.assert_close(choose(ARMS[1],z,d,q)[0],z+d[:,2])
        q[0,:,0]=-20.
        torch.testing.assert_close(choose(ARMS[2],z,d,q)[0],z+d[:,2])
        self.assertTrue((weights(q,"mix")>=0).all())

    def test_correction_and_harm_are_mutually_exclusive(self):
        t=torch.tensor([[[1.,2.],[2.,1.],[1.,2.]],[[2.,1.],[0.,1.],[2.,1.]]])
        labels,prior=classify(t,torch.zeros(2,dtype=torch.long))
        self.assertEqual(prior.tolist(),[False,True])
        self.assertEqual(labels[:,:,0].tolist(),[[1.,0.],[2.,0.]])
        self.assertTrue(labels[0,0,1]>0 and labels[1,0,1]<0)

    def test_feature_map_and_independent_packet(self):
        for s in (1,6):
            y,z=torch.randn(2,2,256,dtype=torch.complex64)
            moves=variations(torch.randn(2,8,256,dtype=torch.complex64))
            raw,prior=torch.randn(2,2,s,2,256)
            edited=torch.randn(2,ACTIONS,s,2,256)
            p,a=torch.randn(2,2,8)
            agreement=torch.randn(2,4)
            features=observations(y,z,moves,raw,prior,edited.flatten(0,1),p,a,agreement)
            single=observations(y[:1],z[:1],moves[:1],raw[:1],prior[:1],edited[0],p[:1],a[:1],agreement[:1])
            self.assertEqual(features.shape,(2,ACTIONS,FEATURES))
            torch.testing.assert_close(single,features[:1])
            model=Value()
            torch.testing.assert_close(model(single),model(features)[:,:1],atol=2.e-6,rtol=2.e-5)

    def test_fold_training_has_no_held_receiver_gradient(self):
        rx=torch.arange(100)%5
        rx[24:48]=rx[:24]
        t=torch.zeros(100,ACTIONS,2)
        t[:,:,0]=torch.randint(3,(100,ACTIONS))
        for k in ARMS[::4]:
            logits=torch.randn(5,100,ACTIONS,4,requires_grad=True)
            loss,_=objective(logits,t,rx,design(k)[0])
            g=torch.autograd.grad(loss,logits)[0]
            for fold in range(5):
                self.assertEqual(int(g[fold,rx==fold].count_nonzero()),0)
                self.assertGreater(float(g[fold,rx!=fold].norm()),0.)

    def test_remove_class_weight(self):
        pred=torch.tensor([.85,.1*BOOST,.05*BOOST,1.]).log()
        self.assertAlmostEqual(float(utility(pred,"flips")),.05,places=6)

    def test_mismatched_or_unowned_stage(self):
        self.assertEqual(sum((group(k) for k in ARMS[::4]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in b.SIDES:
                m=metadata(side,k)
                self.assertTrue(all("/"+side+"/" in p for p in m["sources"]))
                self.assertEqual(m["updates"],4800 if first(k)==k else 0)
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
        for args in (("smoke","target"),("score","lora",ARMS[0]),("train","wisig",ARMS[1]),
                     ("predict","wisig","DGR0")):
            with self.assertRaises(ValueError):
                run(*args)
