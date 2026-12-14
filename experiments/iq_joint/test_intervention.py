import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import bindings as b
from intervention import (ARMS, Intervened, pair_views, physical_regret, identity_regret,
                          intervention_loss, transition_summary, block_summary)
from predict import modes


class InterventionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_same_packet_two_scenes_mate_and_clean(self):
        n = 100
        bank = np.broadcast_to(np.arange(n)[:,None,None]*10 + np.arange(5)[None,:,None],
                               (n,5,24)).astype(np.complex64)
        mates = np.arange(n) ^ 1
        for side in b.SIDES:
            for half in (8,48):
                with patch.object(b, "tensor", side_effect=torch.tensor):
                    ids,x,y,s,offset = pair_views(bank,mates,20,np.random.default_rng(31),half,side)
                self.assertTrue(np.array_equal(ids[:half:2], ids[1:half:2]))
                self.assertTrue(np.array_equal(mates[ids[:half]],ids[half:]))
                self.assertTrue((ids[:half//4] < 20).all() and (ids[half//4:half]>=20).all())
                clean = y[:,0] == x[:,0]
                self.assertFalse((clean[::2] & clean[1::2]).any())
                torch.testing.assert_close(clean[:half], clean[half:])
                self.assertTrue(((s[clean] == x[clean]) & (y[clean] == x[clean])).all())
                self.assertTrue(((s[~clean]-y[~clean])==1).all())
                for i,delta in [(0,1),(1,3)]:
                    change = (y-x)[i::2,0].real
                    self.assertTrue(((change==0) | (change==delta)).all())
                torch.testing.assert_close(offset.bool(), ~clean if side=="wisig" else torch.zeros_like(clean))

    def test_regret_targets_are_detached(self):
        t = torch.zeros(4, 32, dtype=torch.complex64)
        alt = t.clone().requires_grad_()
        z = torch.ones_like(t, requires_grad=True)
        self.assertEqual(physical_regret(t,[z],t).item(),0.)
        physical_regret(z,[alt],t).backward()
        self.assertIsNone(alt.grad)
        self.assertGreater(z.grad.real.sum(),0.)
        other = torch.tensor([[[2.,0.],[0.,2.],[0.,2.],[0.,2.]]],requires_grad=True)
        pred = torch.tensor([[0.,2.],[1.,3.],[0.,2.],[1.,3.]],requires_grad=True)
        val = identity_regret(pred,other,torch.zeros(4,dtype=torch.long),torch.ones(4,dtype=torch.bool))
        val.backward()
        self.assertIsNone(other.grad)
        self.assertLess(pred.grad[0,0],0.)
        self.assertEqual(pred.grad[1:].abs().sum(),0.)
        self.assertEqual(identity_regret(pred,other,torch.zeros(4,dtype=torch.long),
                                         torch.zeros(4,dtype=torch.bool)).item(),0.)

    def test_attribution_across_views(self):
        m = torch.tensor([[True,True,False],[False,True,True]])
        base = torch.tensor([[False,True,False],[True,True,True]])
        stats = transition_summary(dict(full=m,raw=base,context=base,primary=base,secondary=m))
        self.assertEqual(stats["primary"]["bidirectional"],1)
        self.assertEqual(stats["secondary"]["lost"],0)
        t = block_summary(torch.tensor([[[1,-1,0]],[[-1,-1,1]]]))
        self.assertEqual((t["inconsistent"],t["worsened_all_views"]),(1,1))

    def test_forward_and_training_branches(self):
        class Reader(nn.Module):
            def forward(self,v):
                h=v[:,:16].flatten(1)
                return h[:,:10]*4,h
        for n in (256,8192):
            x=torch.randn(4,n,dtype=torch.complex64).repeat_interleave(2,0)
            y=x+.2*torch.randn_like(x)
            for arm in ARMS:
                self.assertEqual(modes(arm),["raw","restored"])
                net=Intervened(arm)
                net.context.operator.copy_(.85*torch.eye(256))
                with torch.no_grad():
                    net.context.kernel[-1].weight.normal_(std=.005)
                    z,_,_,(base,p,q)=net.training_parts(y)
                    torch.testing.assert_close(z,net(y))
                    torch.testing.assert_close(p,net(y,omit="secondary"))
                    torch.testing.assert_close(q,net(y,omit="primary"))
                    torch.testing.assert_close(base,net(y,omit="context"))
                    torch.testing.assert_close(z[:1],net(y[:1]),atol=2e-5,rtol=2e-4)
                loss,_=intervention_loss(net,arm,Reader(),torch.view_as_real,x,y,x,
                                         torch.tensor([0,0,1,1]*2),"lora")
                loss.backward()
                self.assertTrue(all(w.grad is not None and w.grad.isfinite().all()
                                    for w in net.parameters()))
