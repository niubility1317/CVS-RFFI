import unittest
import torch
from torch import nn

import bindings as b
from dual import Dual
from recovery import ARMS, Recovery, align_reference, rescue_loss, recovery_loss
from predict import modes


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_admission_and_gradient(self):
        raw = torch.tensor([[0.,3.],[0.,3.],[3.,0.],[0.,3.],[0.,3.]])
        signal = torch.tensor([[3.,0.],[0.,3.],[3.,0.],[3.,0.],[3.,0.]])
        label = torch.zeros(5, dtype=torch.long)
        keep = torch.tensor([True,True,True,False,True])
        for screened in (False, True):
            pred = torch.tensor([[0.,3.],[0.,3.],[0.,3.],[0.,3.],[6.,0.]],requires_grad=True)
            value, counts = rescue_loss(pred, raw, signal, label, keep, screened)
            self.assertEqual(counts.tolist(), [5,4,3,2,2,1] if screened else [5,4,3,2,3,2])
            value.backward()
            self.assertLess(pred.grad[0,0],0.)
            self.assertEqual(pred.grad[1,0].item()==0.,screened)
            self.assertEqual(pred.grad[2:].abs().sum(),0.)
            v, _ = rescue_loss(pred,raw,signal,label,~keep & keep,screened)
            self.assertEqual(v.item(),0.)

    def test_only_training_reference_is_aligned(self):
        x = torch.randn(2,256,dtype=torch.complex64)
        y = align_reference(x, torch.tensor([0,1]))
        torch.testing.assert_close(y[0],x[0])
        torch.testing.assert_close(y[1,:-24],x[1,24:])
        self.assertEqual(y[1,-24:].abs().sum().item(),0.)
        with self.assertRaises(ValueError):
            Recovery("K2").prepare_source(b.PARENT/"lora","wisig",None)

    def test_no_training_state_or_extra_inputs_at_inference(self):
        class Reader(nn.Module):
            def forward(self, x):
                h = x[:,:16].flatten(1)
                return h[:,:10]*4,h
        for n in (256,8192):
            x = torch.randn(2,n,dtype=torch.complex64).repeat_interleave(2,0)
            y = x + .3*torch.randn_like(x)
            for a in ARMS:
                self.assertEqual(modes(a),["raw","restored"])
                net = Recovery(a)
                net.context.operator.copy_(.75 * torch.eye(256))
                loss, _ = recovery_loss(net,a,Reader(),torch.view_as_real,x,y,x,
                                        torch.tensor([0,0,1,1]),"lora")
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in net.parameters()))
                self.assertEqual(net.diagnostics()["observations"],len(y))
                base = Dual("C3")
                base.load_state_dict(net.state_dict(),strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(base(y),net(y))
                    torch.testing.assert_close(net(y)[:1],net(y[:1]),atol=2e-5,rtol=2e-4)
                with self.assertRaises(TypeError):
                    net(y,x)
