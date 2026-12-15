import unittest
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import bindings as b
from many import ARMS, Balanced, Many, many_loss
from many_render import scene_order, original_layout
from predict import modes


class ManyTests(unittest.TestCase):
    def test_matched_stream_and_unique_corruptions(self):
        for start in range(3):
            bag = Counter(scene_order(start,t,k) for t in range(6) for k in range(2))
            self.assertEqual(bag,Counter({v:2 for v in b.VIEWS[1:]}))
        mates,order = original_layout(np.zeros(8),2)
        np.testing.assert_array_equal(order[mates],order)
        raw = np.zeros((8,5,4),np.complex64)
        extra = np.zeros((8,5,2,2,4),np.complex64)
        for i in range(8):
            raw[i,0] = 1000+i
            for k in range(2):
                raw[i,1+2*k:3+2*k] = 20*i+k+np.array([[0],[.5]])
                for j in range(5):
                    extra[i,j,k] = raw[i,1+2*k:3+2*k]+2*(j+1)
        a = Balanced(mates,2,"lora",False)
        d = Balanced(mates,2,"lora",True,extra)
        seen = [set() for _ in range(8)]
        with patch.object(b,"tensor",torch.tensor):
            for step in range(10):
                ia,xa,ya,_,_ = a(raw,mates,2,None,8,"lora")
                ids,x,y,s,offset = d(raw,mates,2,None,8,"lora")
                np.testing.assert_array_equal(ids,ia)
                torch.testing.assert_close(x,xa)
                torch.testing.assert_close(y==x,ya==x)
                self.assertEqual(int(offset.sum()),0)
                self.assertTrue((s[y!=x]==(y+.5)[y!=x]).all())
                for i,j in enumerate(ids):
                    if y[i,0]!=x[i,0]:
                        seen[j].add(int(y[i,0].real)-20*j)
                if step==7:
                    self.assertEqual(seen,[set(range(12)) for _ in range(8)])
        self.assertEqual(sum(r["clean"] for r in d.coverage().values()),24)
        with self.assertRaises(ValueError):
            d(raw,mates,2,None,8,"wisig")
        with self.assertRaises(ValueError):
            Balanced(np.arange(8),2,"lora",False)

    def test_pyramid_and_native_shapes(self):
        torch.set_num_threads(2)
        class Ref(torch.nn.Module):
            def forward(self, x):
                h = x[:,:16].flatten(1)
                return h[:,:10],h
        for arm in ARMS:
            self.assertEqual(modes(arm),["raw","restored"])
        for n in (256,8192):
            x = torch.randn(2,n,dtype=torch.complex64).repeat_interleave(2,0)
            y = x+.1*torch.randn_like(x)
            torch.manual_seed(95)
            base = Many("N4")
            torch.manual_seed(95)
            model = Many("N5")
            with torch.no_grad():
                torch.testing.assert_close(model(y),base(y))
            opt = torch.optim.AdamW(model.optimizer_groups(),lr=.000065)
            loss,_ = many_loss(model,"N5",Ref(),torch.view_as_real,x,y,x,torch.tensor([0,0,1,1]),"lora")
            loss.backward()
            self.assertGreater(model.context.kernel.decode[-1].weight.grad.abs().sum(),0.)
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters()))
            opt.step()
            with torch.no_grad():
                torch.testing.assert_close(model(y)[:1],model(y[:1]),atol=2e-5,rtol=2e-4)
