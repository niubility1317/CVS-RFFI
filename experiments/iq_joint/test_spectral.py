import unittest
import torch
from torch import nn
import bindings as b
from predict import modes
from spectral import ARMS, SpectralInnovation, SpectralDual, spectral_loss


class SpectralTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_reconstruction_and_phase(self):
        m = SpectralInnovation("J3")
        with torch.no_grad():
            m.transfer[-1].weight.normal_(std=.05)
            for n in (256,8192):
                z,p,q = torch.randn(3,3,n,dtype=torch.complex64)
                z[0].zero_()
                z[0,0], z[0,-1] = 1j, 2-3j
                torch.testing.assert_close(m.synthesize(m.analysis(z)),z,atol=2e-6,rtol=1e-5)
                a,c = m(z,p,q)
                rot = complex(.6,.8)
                x,y = m(rot*z,rot*p,rot*q)
                torch.testing.assert_close(x,rot*a,atol=3e-5,rtol=1e-4)
                torch.testing.assert_close(y,rot*c,atol=3e-5,rtol=1e-4)
                self.assertTrue(torch.isfinite(m(z*0,p*0,q*0)[1]).all())

    def test_branch_selection(self):
        z,p,q = torch.randn(3,2,256,dtype=torch.complex64)
        for arm in ARMS:
            m = SpectralInnovation(arm)
            with torch.no_grad():
                m.transfer[-1].bias.fill_(.2)
                a,c = m(z,p,q)
                self.assertEqual(a.abs().sum().item()>0,arm!="J2")
                self.assertEqual(c.abs().sum().item()>0,arm!="J1")
        with self.assertRaises(ValueError):
            SpectralDual("J3").prepare_source(b.PARENT/"wisig","lora",None)

    def test_joint_training_and_ablations(self):
        class Teacher(nn.Module):
            def forward(self,v):
                h = v[:,:16].flatten(1)
                return h[:,:10]*4,h
        for n in (256,8192):
            x = torch.randn(2,n,dtype=torch.complex64).repeat_interleave(2,0)
            y = x + .18 * torch.randn_like(x)
            for arm in ARMS:
                self.assertEqual(modes(arm),["raw","restored"])
                net = SpectralDual(arm)
                net.context.operator.copy_(.75*torch.eye(256))
                opt = torch.optim.AdamW(net.optimizer_groups(),lr=.000065)
                with torch.no_grad():
                    torch.testing.assert_close(net(y),net(y,omit="spectral"))
                objective,_ = spectral_loss(net,arm,Teacher(),torch.view_as_real,
                                            x,y,x,torch.tensor([0,0,1,1]),"lora")
                objective.backward()
                self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all()
                                    for w in net.parameters()))
                self.assertGreater(net.context.spectral.transfer[-1].weight.grad.abs().sum(),0.)
                opt.step()
                with torch.no_grad():
                    z,_,_,(base,first,second) = net.training_parts(y)
                    torch.testing.assert_close(z,net(y))
                    self.assertGreater((z-net(y,omit="spectral")).abs().sum(),0.)
                    torch.testing.assert_close(first,net(y,omit="secondary"))
                    torch.testing.assert_close(second,net(y,omit="primary"))
                    torch.testing.assert_close(z[:1],net(y[:1]),atol=2e-5,rtol=2e-4)
