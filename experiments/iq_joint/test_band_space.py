import unittest
import torch
from band_space import (ARMS,BandInverse,BandSolver,spectral,waveform,norm,source_cov,
                        make_bases,dot,shared_plane)
from band_space_data import EPOCHS,plan,exposure
from band_space_run import metadata,objective,run
from panel import SCREEN_ARMS
from predict import modes


class BandTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(67)

    def test_excluded_receiver_and_clean_covariance(self):
        x=torch.randn(12,256,dtype=torch.complex64)
        spec=spectral(x).cdouble()
        torch.testing.assert_close(source_cov(x),torch.einsum("bgfi,bgfj->gfij",spec,spec.conj()))
        cov=torch.stack([torch.stack([source_cov(torch.randn_like(x)) for _ in range(2)]) for _ in range(5)])
        a=make_bases(cov)
        cov[1,0]*=1000
        c=make_bases(cov)
        torch.testing.assert_close(a[1],c[1],rtol=0,atol=0)
        self.assertGreater(float((a[5]@a[5].mH-c[5]@c[5].mH).abs().mean()),.001)
        torch.testing.assert_close(a.mH@a,torch.eye(4,dtype=a.dtype).expand_as(a.mH@a))

    def test_equal_visits_and_different_replays(self):
        for side in ("wisig","lora"):
            buf={"ids":torch.cat((torch.arange(200),torch.arange(7000,7600))),
                 "scene":torch.tensor([0,3,1,4,2,5]*2+[2,2,5,5,5,5]+[0,3,1,4,2,5]).repeat(800,1)}
            for uniform,total in ((False,24),(True,18)):
                pairs=plan(uniform)
                visits=EPOCHS*torch.bincount(pairs.flatten(),minlength=25).repeat(800,1)
                counts=exposure(side,buf,visits,uniform)
                self.assertEqual(counts["U"]["min_views"],total)
                self.assertEqual(counts["U"]["corrupt"],600*24*EPOCHS)
                with self.assertRaises(ValueError):
                    exposure(side,buf,visits,not uniform)

    def test_retraction_crossfit_and_gradient(self):
        for n in (256,8192):
            x=torch.randn(4,5,n,dtype=torch.complex64)
            c=torch.zeros(4,1)
            basis=torch.linalg.qr(torch.randn(4,n//256,16,16,4,dtype=torch.complex64)).Q
            s=BandSolver("BS4")
            z,direction,u,noise,spread,harm,a,b=s(x,c,basis,aux=True)
            torch.testing.assert_close(waveform(spectral(x[:,0])),x[:,0])
            torch.testing.assert_close(norm(spectral(z)),norm(spectral(x[:,0])),atol=5e-6,rtol=2e-5)
            for v in (dot(a,b),dot(a,u),dot(b,u)):
                self.assertLess(v.abs().max().item(),1.e-5)
            self.assertLess(shared_plane(b,u,basis).abs().max().item(),1.e-5)
            side="wisig" if n==256 else "lora"
            inputs=(x,c,x[:,1],torch.ones(4,2,n//256,16),None,torch.tensor([1.,0.]))
            value,_=objective(side,s,inputs,basis)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(torch.isfinite(s.read.weight.grad).all())
            for sl in (slice(0,32),slice(32,48)):
                self.assertGreater(float(s.read.weight.grad[sl].abs().sum()),0.)
            torch.testing.assert_close(s(x,torch.ones_like(c),basis),x[:,0],atol=5e-6,rtol=1.e-4)

    def test_deployment_and_isolation(self):
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for s in ("wisig","lora"):
                t=metadata(s,key)
                self.assertIn("/"+s+"/PM0/",t["parent"])
                self.assertFalse(t["target_reads"] or t["U_label_reads"] or t["f_updated"])
        with self.assertRaises(ValueError):
            metadata("wisig","PD0")
        with self.assertRaises(ValueError):
            metadata("all","BS1")
        with self.assertRaises(ValueError):
            run("score","lora","BS5")
        for n in (256,8192):
            m=BandInverse("BS5",n).eval()
            self.assertTrue(all(not p.requires_grad for p in m.prior.parameters()))
            m.basis.copy_(torch.eye(16,dtype=torch.complex64)[:,:4])
            for part in (m.prior.cycle,m.prior.modes):
                part.basis.copy_(torch.randn_like(part.basis)/n**.5)
            m.prior.coef.normal_(std=.1)
            x=torch.randn(2,n,dtype=torch.complex64)
            with torch.no_grad():
                ref=m(x)
                graph=torch.jit.freeze(torch.jit.trace(m,x[:1],check_trace=False))
                torch.testing.assert_close(graph(x[1:]),ref[1:],atol=2.e-5,rtol=1.e-4)
