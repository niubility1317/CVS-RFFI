import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from noise_response import (ARMS,Transfer,basis,objective,restore,first,group)
from noise_response_run import guided_delta,metadata,run,soft_target


class NoiseResponseTests(unittest.TestCase):
    def test_reference_and_single_packet(self):
        torch.manual_seed(71)
        for n in b.N.values():
            net=Transfer()
            y,z,a,c=torch.randn(4,3,n,dtype=torch.complex64)
            u=basis(y,z,a,c)
            noise,d=net(u)
            torch.testing.assert_close(noise,u[:,2])
            self.assertEqual(int(torch.count_nonzero(d)),0)
            with torch.no_grad():
                for op in net.out:
                    op[-1].weight.normal_(0,.002)
            output=net(u)
            single=net(basis(y[:1],z[:1],a[:1],c[:1]))
            for i in range(2):
                torch.testing.assert_close(single[i],output[i][:1],rtol=2.e-4,atol=2.e-5)

    def test_backward_paths(self):
        net=Transfer()
        x=torch.randn(100,6,256,dtype=torch.complex64)
        n,d=net(x)
        obj=objective((n,d),torch.randn_like(n),torch.randn_like(d),x,True)
        self.assertTrue(obj.isfinite())
        torch.autograd.backward((obj,d),(None,.0001*torch.ones_like(d)))
        for module in net.out:
            self.assertGreater(module[-1].weight.grad.abs().sum(),0.)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)

    def test_pamf_microbatch_chain_rule(self):
        z=torch.randn(57,8,dtype=torch.complex64,requires_grad=True)
        t=torch.randn(57,8).softmax(1)
        def reader(v):
            return v.real+v.imag*.3
        full=(F.kl_div(reader(z).log_softmax(1),t,reduction="none").sum(1).clamp_min(0.)+.05).log().mean()
        g=torch.autograd.grad(full,z)[0]
        with patch("noise_response_run.b.forward",side_effect=lambda _,v,s:(reader(v),None)):
            loss,gradient=guided_delta(None,lambda u:u,"wisig",z,t)
        torch.testing.assert_close(full,loss)
        torch.testing.assert_close(g,gradient)

    def test_frozen_conflict_and_output_rules(self):
        x=torch.tensor([[4.,0.],[0.,4.]])
        base=torch.rand_like(x)
        torch.testing.assert_close(soft_target(x,x.flip(1),base),base.softmax(1))
        y,d=torch.randn(2,3,256,dtype=torch.complex64)
        for k in ARMS[::4]:
            j=group(k)
            torch.testing.assert_close(restore(j[0],y,y-d,d),y-d)
            torch.testing.assert_close(restore(j[1],y,None,d),y+d)
            torch.testing.assert_close(restore(j[2],y,None,d),y+.25*d)
            torch.testing.assert_close(restore(j[3],y,y-d,d),y)

    def test_independent_source_and_reader(self):
        self.assertEqual(sum((group(k) for k in ARMS[::4]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in b.SIDES)
            self.assertEqual(a["updates"],2400 if k==first(k) else 0)
            for name in ("source","parent","sources","reader_seed","bank"):
                self.assertNotEqual(a[name],c[name])
            self.assertFalse(a["f_updated"] or c["target_reads"] or c["U_label_reads"])
        for args in (("train","wisig","NRE0"),("score","lora",ARMS[0]),
                     ("train","lora",ARMS[3]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
