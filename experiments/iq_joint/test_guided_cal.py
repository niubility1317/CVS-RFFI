import unittest
import numpy as np
import torch
from torch import nn
from calibration_data import selected_ids
from guided_cal import ARMS, Head, Guided, objective, BATCH, STEPS
from panel import CORRECTIONS
from many import Many
from predict import modes
import bindings as b


class GuidedTests(unittest.TestCase):
    def test_matched_roles_and_budgets(self):
        for side in b.SIDES:
            l,u = b.ROLES[side]
            ids = selected_ids(side,l,u-300)
            self.assertEqual(len(np.unique(ids)),2048)
            self.assertEqual(int((ids<l).sum()),512)
            self.assertLess(ids.max(),l+u-300)
            self.assertEqual(STEPS*BATCH[side]%(2048*14),0)

    def test_guidance_gradient_and_frozen_parent(self):
        torch.set_num_threads(2)
        class Reader(nn.Module):
            def forward(self,x):
                h = x[:,:24].flatten(1)
                return h[:,:10],h
        reader = Reader()
        parent = Many("N5").eval().requires_grad_(False)
        # A scratch N5 has both corrections identically zero until its first update.
        parent.context.kernel.local[-1].bias.uniform_(-.25,.25)
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            y = x+.3*torch.randn_like(x)
            for arm in ARMS:
                self.assertIn(arm,CORRECTIONS)
                self.assertEqual(modes(arm),["raw","restored"])
                head = Head(arm)
                net = Guided(parent,head)
                torch.testing.assert_close(net(y,omit="full"),net(y,omit="calibration"))
                value,_ = objective(arm,parent,head,reader,torch.view_as_real,"lora",x,y,x)
                value.backward()
                self.assertTrue(all(p.grad is None for p in parent.parameters()))
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters()))
                self.assertGreater(head.core.layers[-1].weight.grad.abs().sum(),0.)
                with torch.no_grad():
                    head.core.layers[-1].bias.fill_(.1)
                    torch.testing.assert_close(net(y[:1]),net(y)[:1],rtol=1e-4,atol=2e-5)
