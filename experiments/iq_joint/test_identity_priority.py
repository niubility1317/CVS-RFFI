import unittest
from unittest.mock import patch
import torch
import bindings as b
from identity_priority import (ARMS,Editor,config,no_worse,inner,remove_conflict,
                               step,tangent_gradient)
from identity_priority_run import metadata,run
from identity_repair_run import metadata as previous
from panel import SCREEN_ARMS
from predict import modes


class PriorityTests(unittest.TestCase):
    def test_complex_projection_independent_even_when_batch_agrees(self):
        g=torch.tensor([[1j,0],[1+0j,0],[0,0]])
        p=torch.tensor([[2-3j,2j],[10+1j,0],[2+3j,1]])
        self.assertGreater(float(inner(g,p).sum()),0.)
        fixed=remove_conflict(p,g)
        torch.testing.assert_close(fixed[0],torch.tensor([2+0j,2j]))
        torch.testing.assert_close(fixed[1:],p[1:])
        torch.testing.assert_close(fixed[:1],remove_conflict(p[:1],g[:1]))
        self.assertTrue((inner(g,fixed)>=0).all())

    def test_guard_preserves_the_frozen_answer(self):
        base=torch.randn(100,32,dtype=torch.complex64)
        goal=torch.randn_like(base)
        factor=torch.ones(100,1)
        u=base.clone().requires_grad_(True)
        loss=no_worse(u,base,goal,factor)
        self.assertEqual(float(loss),0.)
        self.assertEqual(int(torch.count_nonzero(torch.autograd.grad(loss,u)[0])),0)
        self.assertGreater(float(no_worse(2*base-goal,base,goal,factor)),0.)

    def test_interventions_keep_checkpoint_schema_and_packet_locality(self):
        torch.manual_seed(957)
        for n in b.N.values():
            x=torch.randn(2,6,n,dtype=torch.complex64)
            a,c=Editor("IPP3"),Editor("IPP5")
            for branch in a.out:
                branch[-1].weight.data.normal_(0,.01)
            c.load_state_dict(a.state_dict(),strict=True)
            torch.testing.assert_close(a(x)/32,c(x))
            torch.testing.assert_close(c(x)[:1],c(x[:1]),rtol=3.e-4,atol=1.e-5)

    def test_tangent_moves_toward_teacher_and_skips_satisfied_margin(self):
        z=torch.zeros(30,8,dtype=torch.complex64)
        z[0,0]=3+2j
        y=torch.zeros(30,dtype=torch.long)
        targets=[None,None,None,y,y+1.,y+1.,y]
        def reader(x):
            return (torch.stack([x[:,0].real,x[:,0].imag],1),)
        _,g=tangent_gradient(reader,lambda u:u,z,targets,torch.ones(30,1),torch.zeros_like(z))
        self.assertTrue(g.isfinite().all())
        self.assertEqual(int(g[0].count_nonzero()),0)
        self.assertTrue((g[1:,0].real<0).all() and (g[1:,0].imag>0).all())

    def test_uncapped_gradient_acts_even_when_prior_is_feasible(self):
        # Physical gradient vanishes at the prior. The identity correction must survive.
        n=256
        x=torch.randn(100,6,n,dtype=torch.complex64)
        y=torch.zeros(100,dtype=torch.long)
        goal=torch.randn_like(x[:,0])
        a=y+1.
        batch=(x,a[:,None],None,goal,y,y,y,y,a,a,y)
        with patch("identity_priority.gradient",return_value=(torch.tensor(0.),torch.ones_like(goal))), \
             patch.object(torch.Tensor,"cuda",lambda self:self):
            net=Editor("IPP3")
            stats=step(net,batch,torch.arange(100),config("IPP3"),None,None)
            self.assertEqual(float(stats[2]),0.)
            self.assertGreater(float(net.out[0][-1].bias.grad.norm()),0.)

    def test_contracts_and_source_bank_reuse(self):
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in b.SIDES:
                m=metadata(side,k)
                source=previous(side,"IDP4")
                for field in ("bank","paired_bank","parent","reader_seed","source","seed","updates","sources"):
                    self.assertEqual(m[field],source[field])
                self.assertTrue(m["teacher"])
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
                for path in m["sources"]+[m["bank"],m["paired_bank"]]:
                    self.assertIn("/"+side+"/",path+"/")
        for args in (("score","lora",ARMS[0]),("train","wisig","IDP4"),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
