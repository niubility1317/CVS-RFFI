import unittest
from unittest.mock import patch
import torch
import bindings as b
from local_step import (analysis,synthesize,describe,combine,effects,Trust,ARMS,
                        group,loss_function,local_reference,Recovery)
from local_step_run import metadata,run
from panel import SCREEN_ARMS
from predict import modes


class LocalStep(unittest.TestCase):
    def test_synthesis_and_exact_stop(self):
        for n in b.N.values():
            y=torch.randn(3,n,dtype=torch.complex64)
            base=torch.randn_like(y)
            diff=.1*torch.randn(3,4,n,dtype=y.dtype)
            x,d=describe(y,base,diff)
            self.assertEqual(x.shape,(3,4,64,19))
            torch.testing.assert_close(synthesize(analysis(diff)),diff,atol=1.e-6,rtol=2.e-5)
            w=torch.zeros(3,4,64)
            self.assertTrue(torch.equal(combine(base,d,w),base))
            w[:,2]=1.
            torch.testing.assert_close(combine(base,d,w),base+diff[:,2])
            u=Trust()
            for a,t in zip(u(x),u(x[:1]),strict=True):
                torch.testing.assert_close(a[:,:1],t,rtol=1.e-4,atol=3.e-6)

    def test_oracle_order_and_region(self):
        teacher=torch.tensor([[6.,0.],[0.,6.]])
        table=teacher[:,None].expand(-1,13,-1).clone()
        table[0,0]=teacher[1]
        table[1,4]=teacher[0]
        value=effects(table,teacher)
        self.assertTrue((value[0]>0).all() and (value[1,1,0]<0).all())
        self.assertEqual(float(value[1,2].abs().sum()),0.)
        head=Trust()
        r=torch.ones(5,2,4,3)
        r[0]=-.1
        f=torch.zeros(5,2,4,64,3)
        f[:,:,:,12,0]=-1.
        self.assertTrue((head.allocate("LSA0",r,f)>0).all())
        self.assertEqual(float(head.allocate("LSA1",r,f).sum()),0.)
        v=head.allocate("LSA2",r,f)
        self.assertTrue((v[:,:,12]==0).all() and (v[:,:,11]>0).all() and (v.sum(1)<=1.).all())

    def test_excluded_fold_no_leakage(self):
        head=Trust()
        x=torch.randn(10,4,64,19)
        y=torch.randn(10,256,dtype=torch.complex64)
        z=torch.randn_like(y)
        d=analysis(torch.randn(10,4,256,dtype=y.dtype))
        labels=local_reference(d,z,z,y,y,y)
        self.assertTrue((labels[...,2]==0).all())
        truth=torch.randn(10,4,3,2)
        rx=torch.arange(10)%5
        for key in ("LSA0","LSA4","LSA8","LSA12"):
            pred=head(x)
            grad=torch.autograd.grad(loss_function(key,pred,truth,labels,rx),pred)
            for i in range(5):
                for g in grad:
                    self.assertTrue((g[i,rx==i]==0).all())
                    self.assertGreater(float(g[i,rx!=i].abs().sum()),0)

    def test_reject_mismatched_reader_and_group(self):
        self.assertEqual(len(ARMS),16)
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            self.assertEqual(len(group(key)),4)
            for side in b.SIDES:
                m=metadata(side,key)
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
                self.assertTrue(all("/"+side+"/" in path for path in m["proposals"]))
        for mode,side,k in (("predict","lora","LSA3"),("score","lora","LSA4"),("train","wisig","HX8")):
            with self.assertRaises(ValueError):
                run(mode,side,k)
        with patch("local_step_run.load",return_value=None),patch.object(b,"read",return_value=metadata("lora","LSA0")):
            with self.assertRaises(ValueError):
                run("predict","wisig","LSA0")

    def test_parameter_count(self):
        model=Recovery("LSA12",256)
        self.assertEqual(sum(p.numel() for p in model.parameters()),10647251)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),61955)
