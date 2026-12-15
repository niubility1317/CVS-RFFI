import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

import bindings as b
from stagewise import ARMS, EarlyViews, local_risk, loss
from stagewise_run import recipe, early_parent
from panel import SCREEN_ARMS
from predict import modes
from many import Many
import refine_run


class StageTests(unittest.TestCase):
    def test_seed_sequence_and_coverage(self):
        # Encode slot, environment, clean packet and noiseless partner in the values.
        n = 40
        mate = np.arange(n)^1
        bank = np.zeros((n,5,2),np.complex64)
        extra = np.zeros((n,5,2,2,2),np.complex64)
        bank[:,0] = -1
        for i in range(n):
            for k in range(2):
                bank[i,1+2*k:3+2*k] = 100*i+k+np.array([[0],[.25]])
                for j in range(5):
                    extra[i,j,k] = bank[i,1+2*k:3+2*k]+2*(j+1)
        seen = [set() for _ in range(n)]
        rng = np.random.default_rng(2026121511)
        base = np.random.default_rng(2026121511)
        with patch.dict(b.ROLES,{"wisig":(10,330)}),patch.object(b,"tensor",torch.tensor):
            sample = EarlyViews("wisig",extra)
            for _ in range(30):
                ids,x,y,s,offset = sample(bank,mate,10,rng,8,"wisig")
                a = np.r_[base.integers(10,size=2),base.integers(10,40,size=6)]
                env = np.tile(base.integers(0,2,8),2)
                clean = np.tile(base.random(8)<.15,2)
                np.testing.assert_array_equal(ids,np.r_[a,mate[a]])
                np.testing.assert_array_equal(offset.numpy(),~clean)
                torch.testing.assert_close(y[clean],x[clean])
                code = y.real[:,0].numpy()-ids*100
                np.testing.assert_array_equal(code[~clean]%2,env[~clean])
                np.testing.assert_array_equal(code[:8][~clean[:8]],code[8:][~clean[8:]])
                torch.testing.assert_close(s[~clean],y[~clean]+.25)
                for i,v in zip(ids[~clean],code[~clean]):
                    seen[i].add(v)
            self.assertEqual(sum(j["unique"] for j in sample.coverage().values()),sum(map(len,seen)))
            self.assertEqual(len(set().union(*seen)),12)
            with self.assertRaises(ValueError):
                sample(bank,mate,10,rng,8,"lora")

    def test_assignments_and_mismatched_parent(self):
        for arm in ARMS:
            self.assertIn(arm,SCREEN_ARMS)
            self.assertEqual(modes(arm),["raw","restored"])
        for k in ARMS[1:]:
            cfg = recipe("wisig",k,training=False)
            self.assertIs(cfg.parent,refine_run.parent if k=="G1" else early_parent)
            self.assertEqual(cfg.STEPS,12536)
        with patch.object(b,"source_parent",return_value=b.PARENT/"wisig"), \
             patch.object(b,"read",return_value=dict(side="lora",stage="G0",source=str(b.PARENT/"lora"),
                 steps=6000,seed=2026121511,target_reads=0,U_label_reads=0,initialization="scratch")):
            with self.assertRaises(ValueError):
                early_parent("wisig")

    def test_train_only_penalty(self):
        torch.set_num_threads(2)
        class Reader(nn.Module):
            def forward(self,x):
                h=x[:,:20].flatten(1)
                return h[:,:10],h
        for n in (256,8192):
            x = torch.randn(2,n,dtype=torch.complex64).repeat_interleave(2,0)
            y = x+.08*torch.randn_like(x)
            z = torch.zeros_like(x)
            self.assertEqual(float(local_risk(z,z,z)),0.)
            self.assertLess(local_risk(x,y,x),local_risk(y,y,x))
            self.assertGreater(local_risk(y,x,x),local_risk(y,y,x))
            model = Many("N5")
            def objective(arm):
                return loss(model,arm,Reader(),torch.view_as_real,x,y,x,torch.tensor([0,0,1,1]),"lora")[0]
            with torch.no_grad():
                base = objective("G3")
            val = objective("G4")
            self.assertGreater(float(val.detach()-base),0.)
            self.assertLess(float(val.detach()-base),.10)
            val.backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all()
                                for w in model.parameters()))
