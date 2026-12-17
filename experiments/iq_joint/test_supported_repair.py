import unittest
import torch

from panel import SCREEN_ARMS
from predict import modes
from supported_repair import ARMS,ValueInverse,ValueHead,objective,targets
from supported_repair_run import clip_folds,metadata,run


class ValueTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(69)

    def test_mask_uses_matched_noise_and_teacher(self):
        x=torch.zeros(2,16,24)
        wave=torch.zeros(2,16,9)
        identity=torch.zeros(2,1,9)
        identity[1,0,1]=.1
        noise=torch.ones(2,16,1)
        noise[:,8:]=-1.
        labels=(wave,wave.mean(1,True),identity,noise,None)
        gain,mask=targets(x,labels,True,3)
        self.assertEqual(float(mask[0].sum()),0.)
        self.assertEqual(float(mask[1].sum()),8.)
        self.assertAlmostEqual(float(gain[1,0,0]),-.06,places=6)
        self.assertEqual(float(targets(x,labels,False,3)[1].sum()),1.)
        self.assertEqual(float(targets(x,labels,True,0)[1].sum()),32.)

    def test_folds_and_empty_supervision(self):
        x=torch.randn(25,16,24)
        labels=[torch.rand(25,m,n) for m,n in ((16,9),(1,9),(1,9),(16,1),(16,1))]
        rx=torch.arange(5).repeat_interleave(5)
        model=ValueHead("PV7")
        def grads():
            model.zero_grad(set_to_none=True)
            loss=objective(model,model(x),x,labels,rx)
            self.assertTrue(loss.isfinite())
            loss.backward()
            clip_folds(model,.0001)
            return torch.cat([p.grad.flatten(1) for p in model.parameters()],1)
        a=grads()
        x[:5]*=3
        b=grads()
        torch.testing.assert_close(a[0],b[0],atol=0,rtol=0)
        self.assertGreater(float((a[1:]-b[1:]).abs().sum()),0.)
        labels[2].zero_()
        self.assertTrue(grads().isfinite().all())

    def test_no_intervention_mass_and_isolation(self):
        x=torch.randn(4,16,24)
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                m=metadata(side,key)
                self.assertIn("/"+side+"/PM0/",m["parent"])
                self.assertTrue(m["bank"].endswith("/"+side))
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
            net=ValueHead(key)
            good,bad,p=net(x)
            forced=net.decide((good,bad,p),True)
            zero=net.decide((good,bad,torch.full_like(p,-100.)))
            torch.testing.assert_close(zero,torch.zeros_like(zero) if net.rule else forced)
        with self.assertRaises(ValueError):
            run("score","lora","PV7")
        with self.assertRaises(ValueError):
            metadata("wisig","QS1")

    def test_single_packet_execution(self):
        for n in (256,8192):
            net=ValueInverse("PV7",n).eval()
            self.assertTrue(all(not p.requires_grad for p in net.prior.parameters()))
            net.prior.coef.normal_(std=.1)
            for block in (net.prior.cycle,net.prior.modes):
                block.basis.copy_(torch.randn_like(block.basis)/n**.5)
            x=torch.randn(2,n,dtype=torch.complex64)
            with torch.no_grad():
                y=net(x)
                graph=torch.jit.freeze(torch.jit.trace(net,x[:1],check_trace=False))
                torch.testing.assert_close(graph(x[1:]),y[1:],rtol=1.e-4,atol=2.e-5)
