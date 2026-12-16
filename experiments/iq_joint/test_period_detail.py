import unittest
import torch

from iq_inverse import delay
from panel import SCREEN_ARMS
from period_detail import CycleFrame,DetailInverse,ARMS
from period_detail_run import metadata,losses,run
from predict import modes
from probe_period_error import partition


class DetailTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(66)

    def test_projection_matches_intervention(self):
        for n,gap in ((256,24),(8192,0)):
            f=CycleFrame(n)
            z,r=torch.randn(2,3,n,dtype=torch.complex64)
            angle=f.rotation(z)
            want=partition(z,r,gap)[1]
            local=f.detail(f.grid(r,angle))
            torch.testing.assert_close(f.waveform(local,angle),want,atol=2.e-6,rtol=2.e-5)
            torch.testing.assert_close(f.detail(local),local)
            self.assertLess(float(f.common(local).abs().max()),1.e-6)
            if gap:
                self.assertEqual(int(f.waveform(local,angle)[:,-gap:].count_nonzero()),0)

    def test_exact_physical_terms_cancel(self):
        for n in (256,8192):
            f=CycleFrame(n)
            z,y,s,x=torch.randn(4,3,n,dtype=torch.complex64)
            a=f.rotation(z)
            shift=torch.rand(3,1)
            gain=torch.randn(3,1,dtype=torch.complex64)
            def align(v):
                return gain*((1-shift)*v+shift*delay(v,-24))
            def project(v):
                return f.detail(f.grid(v,a))
            ds=project(align(s)-z)
            torch.testing.assert_close(project(align(y)-z)-ds,project(align(y-s)))
            torch.testing.assert_close(ds-project(align(s)-x),project(x-z))

    def test_source_only(self):
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                row=metadata(side,key)
                self.assertEqual(row["teacher"],key=="PD3")
                self.assertIn("/"+side+"/PM0/",row["parent"])
                self.assertFalse(row["f_updated"] or row["U_label_reads"] or row["target_reads"])
        with self.assertRaises(ValueError):
            run("score","lora","PD1")
        with self.assertRaises(ValueError):
            metadata("wisig","RF2")
        with self.assertRaises(ValueError):
            metadata("all","PD0")

    def test_single_inputs_and_physical_gradients(self):
        for n,key in ((256,"PD0"),(256,"PD2"),(8192,"PD3")):
            m=DetailInverse(key,n).eval()
            for part in (m.prior.cycle,m.prior.modes):
                part.basis.copy_(torch.randn_like(part.basis)/n**.5)
            m.prior.coef.normal_(std=.1)
            x=torch.randn(2,n,dtype=torch.complex64)
            t=torch.ones(2,n//64,16)
            side="wisig" if n==256 else "lora"
            loss,_=losses(m,side,(None,x,x,.95*x,None,t),None,0.)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(m.thermal.weight.grad.abs().sum()),0)
            self.assertGreater(float(m.channel[-1].weight.grad.abs().sum()),0)
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.prior.parameters()))
            with torch.no_grad():
                z=m(x)
                if key!="PD0":
                    f=m.frame
                    prior=m.prior(x)
                    self.assertLess(float(f.common(f.grid(z-prior,f.rotation(prior))).abs().max()),1.e-5)
                script=torch.jit.freeze(torch.jit.trace(m,x[:1],check_trace=False))
                torch.testing.assert_close(script(x[1:]),z[1:],atol=2.e-5,rtol=1.e-4)
