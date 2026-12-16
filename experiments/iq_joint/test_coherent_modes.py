import unittest
import torch
import numpy as np
from test_local_anchor import Readout
from coherent_modes import CoherentModes,unit,ARMS
from coherent_modes_run import geometry,losses,run
from predict import modes
from panel import SCREEN_ARMS


class ModeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(62)

    def test_geometry_does_not_demand_different_labels(self):
        teacher=torch.randn(8,32)
        h=teacher.clone()
        conf=torch.ones(8)
        self.assertEqual(float(geometry(h,teacher,conf)),0.)
        self.assertGreater(float(geometry(h.flip(0),teacher,conf)),0.)
        self.assertEqual(float(geometry(h.flip(0),teacher,conf*0)),0.)

    def test_whitening_and_reference_are_per_packet(self):
        r=unit(torch.tensor([0j,1j,2+2j]))
        torch.testing.assert_close(r.abs(),torch.ones(3))
        for n in (256,8192):
            model=CoherentModes("CM3",n).eval()
            with torch.no_grad():
                model.basis.copy_(torch.randn_like(model.basis)/n**.5)
                model.eigen.copy_(torch.logspace(.5,-5,64))
                model.transform[-1].weight.normal_(std=.02)
                x=torch.randn(2,n,dtype=torch.complex64)
                z=model(x)
                torch.testing.assert_close(z[:1],model(x[:1]),rtol=2.e-4,atol=5.e-5)
                self.assertGreater((z-model(x,omit="modes")).abs().mean(),0)
                self.assertGreater((z-model(x,omit="anchor")).abs().mean(),0)

    def test_gradient_without_identities(self):
        ids=np.repeat([0,2,3,4],2)
        bank=torch.randn(6,256,dtype=torch.complex64)
        x=bank[ids]
        tag=torch.rand(8,4,16)
        batch=(ids,x,x+.2*torch.randn_like(x),x,torch.arange(8)%2,tag)
        data=torch.view_as_real(bank)
        ref=Readout().eval().requires_grad_(False)
        cache=data,*ref(data)
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            net=CoherentModes(key,256)
            net.basis.copy_(torch.randn_like(net.basis)/16)
            value,_,_=losses(net,ref,torch.view_as_real,cache,"lora",batch,1.)
            value.backward()
            self.assertTrue(net.valid_gradient())
            self.assertTrue(torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.)))
            self.assertTrue(all(p.grad is None for p in ref.parameters()))
        with self.assertRaises(ValueError):
            run("predict","lora","CP3")
        with self.assertRaises(ValueError):
            run("score","lora","CM0")
