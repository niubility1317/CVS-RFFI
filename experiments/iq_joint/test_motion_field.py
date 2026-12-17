import unittest
import torch
import bindings as b
from motion_field import (CUTS,ARMS,Motion,describe,fields,weights,combine,
                          group,resample,loss_function)
from motion_field_run import metadata,run,signal_for
from motion_cuts import peak
from panel import SCREEN_ARMS
from predict import modes


class MotionTest(unittest.TestCase):
    def test_controlled_lags(self):
        for n in b.N.values():
            x=torch.randn(2,n,dtype=torch.complex64)
            for cut in CUTS:
                self.assertTrue((peak(x,x,cut)==-cut).all())
                self.assertTrue((peak(x,x,cut,True)==0).all())
                self.assertEqual(describe(x,x,cut).shape,(2,16,26))
            with self.assertRaises(ValueError):
                describe(x,x,40)
            moved=resample(x,torch.stack([torch.full((n,),t) for t in (-1.,0.,1.)]))
            self.assertTrue(torch.equal(moved[:,1],x))
            torch.testing.assert_close(moved[:,2,3:-3],x[:,4:-2])
            torch.testing.assert_close(moved[:,0,3:-3],x[:,2:-4])
            self.assertTrue(torch.equal(x[:,0],moved[:,0,0]))

    def test_abstain_and_restricted(self):
        z=torch.randn(5,256,dtype=torch.complex64)
        moved=resample(z,fields(256))
        scores=-torch.ones(5,5,12)
        scores[:,:,10]=1.
        a=weights(ARMS[0],scores)
        self.assertTrue(torch.equal(combine(z,moved,a),z))
        self.assertTrue((weights(ARMS[1],scores)[:,10]>.98).all())
        self.assertTrue(torch.equal(combine(z,moved,weights(ARMS[1],-scores.abs())),z))

    def test_gradients_and_fold_exclusion(self):
        x=torch.randn(10,5,16,26)
        target=torch.randn(10,12,2)
        truth=torch.rand(10,16,2)
        j=torch.arange(10)%5
        for k in ARMS[::2]:
            net=Motion()
            loss_function(k,net,x,target,truth,torch.zeros_like(j),j).backward()
            for p in net.parameters():
                self.assertEqual(float(p.grad[0].abs().sum()),0.)
                self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(float(net.encoder[0].weight.grad[1:].abs().sum()),0.)

    def test_no_neighbor_dependency(self):
        net=Motion()
        for n in b.N.values():
            x=torch.randn(3,n,dtype=torch.complex64)
            feats=describe(x,x)
            torch.testing.assert_close(net(feats)[0][:,:1],net(feats[:1])[0])

    def test_contract_and_stage_exclusions(self):
        self.assertEqual(sum((group(k) for k in ARMS[::2]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in ("wisig","lora"))
            for field in ("reader_seed","parent","source_bank","source"):
                self.assertNotEqual(a[field],c[field])
            self.assertFalse(a["f_updated"] or a["target_reads"] or c["U_label_reads"])
        for args in (("score","lora",ARMS[0]),("predict","wisig",ARMS[1]),
                     ("train","other",ARMS[0]),("train","wisig","CFX1")):
            with self.assertRaises(ValueError):
                run(*args)
        with self.assertRaises(ValueError):
            signal_for("wisig",(None,None,None),torch.arange(8).reshape(2,4),None)
        with self.assertRaises(ValueError):
            b.roles("lora","U_s",labels=True)
        with self.assertRaises(ValueError):
            b.roles("wisig","V")
