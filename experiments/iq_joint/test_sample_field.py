import unittest
import torch
import bindings as b
from sample_field import (Field,ARMS,group,detail_input,features,objective,projections,restore)
from sample_field_run import metadata,run,paired_order,teacher_step
from panel import SCREEN_ARMS
from predict import modes
from risk_field_run import clip_folds


class SampleFieldTests(unittest.TestCase):
    def test_physical_order_and_redraws(self):
        info=torch.tensor([(10000+i,i//80,k,-1 if k==24 else k%6) for i in range(400) for k in range(25)])
        order=paired_order(info,torch.Generator().manual_seed(8))
        self.assertEqual(order.shape,(100,100))
        self.assertTrue(torch.equal(order.flatten().sort().values,torch.arange(10000)))
        left,right=info[order[:,:24]],info[order[:,24:48]]
        self.assertTrue(torch.equal(left[:,:,[0,1,3]],right[:,:,[0,1,3]]))
        self.assertTrue(torch.equal(left[:,:,2]+18,right[:,:,2]))
        for r in range(5):
            self.assertTrue(((info[order,1]==r).sum(1)==20).all())
        info[18,3]=-2
        with self.assertRaises(ValueError):
            paired_order(info,torch.Generator())

    def test_real_inner_product(self):
        for n in b.N.values():
            a=torch.randn(5,2,n,dtype=torch.complex64)
            d=torch.randn(2,12,n,dtype=torch.complex64)
            matched=projections(a,d)
            expected=(a[:,:,None].conj()*d[None]).real.reshape(5,2,12,8,-1).mean(-1)
            torch.testing.assert_close(matched,expected,atol=1.e-5,rtol=1.e-5)

    def test_order_and_single_input(self):
        for n in b.N.values():
            y,z=torch.randn(2,2,n,dtype=torch.complex64)
            c=torch.randn(2,12,n,dtype=y.dtype)
            x=features(y,z,c)
            for k in ARMS[:6:3]:
                head=Field(k)
                with torch.no_grad():
                    head.decode.weight.normal_(0,.001)
                out=head(y,z,c,x)
                one=head(y[:1],z[:1],c[:1],x[:1])
                for key in group(k):
                    torch.testing.assert_close(restore(key,z,c,out)[0][:1],
                              restore(key,z[:1],c[:1],one)[0],atol=1.e-4,rtol=1.e-4)
                self.assertEqual(out[-1].shape,(5,2,n))
            raw=detail_input(y,z,c[:,-1],True)
            coarse=detail_input(y,z,c[:,-1],False)
            self.assertEqual(raw.shape,coarse.shape)
            self.assertGreater(float((raw-coarse).abs().mean()),0.)

    def test_finite_loss_and_fold_isolation(self):
        y,z=torch.randn(2,50,256,dtype=torch.complex64)
        c=torch.randn(50,12,256,dtype=y.dtype)
        x=features(y,z,c)
        for key in ARMS[::3]:
            net=Field(key)
            out=net(y,z,c,x)
            loss=objective(key,out,torch.randn(50,12),torch.randn(50,12,4,3),
                           torch.rand(50,16),torch.zeros(50,dtype=torch.long),y,z)
            loss.backward()
            norms=clip_folds(net)
            self.assertEqual(float(norms[0]),0.)
            self.assertGreater(float(norms[1:].min()),0.)
            self.assertGreater(float(net.decode.weight.grad.abs().sum()),0.)

    def test_damping_and_zero_signal(self):
        err,g=torch.randn(2,6,256,dtype=torch.complex64)
        value=torch.rand(6)
        d=teacher_step(value,g,err)
        self.assertTrue(((d*g.conj()).real.sum(1)<=0).all())
        self.assertTrue((d.norm(dim=1)<=.5*err.norm(dim=1)+1.e-6).all())
        self.assertTrue((teacher_step(value*0,g,err)==0).all())
        self.assertTrue((teacher_step(value,g*0,err*0)==0).all())

    def test_scoring_permissions(self):
        self.assertEqual(sum((group(k) for k in ARMS[::3]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in b.SIDES)
            for field in ("reader_seed","source_bank","parent","bank","sources"):
                self.assertNotEqual(a[field],c[field])
            self.assertFalse(a["f_updated"] or c["target_reads"] or a["U_label_reads"])
        for args in (("score","lora",ARMS[0]),("predict","lora",ARMS[1]),
                     ("train","wisig","BIP9"),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
        with self.assertRaises(ValueError):
            b.roles("wisig","U_s",labels=True)
