import unittest
from unittest.mock import patch
import torch

import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from pair_rank import ARMS,design,RankHead,objective,origin,values
from pair_rank_run import metadata,run
from export_shared import BenefitSolve


class Ranking(unittest.TestCase):
    def test_preferences_and_fold_isolation(self):
        # All packets prefer the first edit and reject the last.
        z=torch.zeros(5,8,4)
        z[:,0,0]=.5
        z[:,-1,1]=.5
        z[:,1,2]=.8
        z[:,2,3]=.8
        self.assertTrue((values(z,True)[:,2]>values(z,True)[:,1]).all())
        self.assertTrue((values(z,False)[:,0]==0).all())
        rx=torch.arange(5)
        assigned=torch.eye(5)
        for robust in (True,False):
            pred=torch.zeros(5,5,8,requires_grad=True)
            val=objective(pred,z,rx,assigned,robust,False)
            g=torch.autograd.grad(val,pred)[0]
            self.assertEqual(float(g[rx,rx].abs().sum()),0.)
            self.assertLess(float(g[:,:,0].sum()),0.)
            self.assertGreater(float(g[:,:,-1].sum()),0.)
            # Perturbing an excluded packet's target and group leaves its fold intact.
            z1=z.clone()
            z1[0]=torch.rand_like(z1[0])
            groups=assigned.clone()
            groups[0]=groups[1]
            new=torch.autograd.grad(objective(pred,z1,rx,groups,robust,False),pred)[0]
            torch.testing.assert_close(g[0],new[0])

    def test_abstention_scope_and_unanimity(self):
        pred=torch.full((5,4,8),-1.)
        pred[:,1,7]=2.
        pred[:,1,2]=.5
        pred[:,2,0]=2.
        pred[0,2,0]=-.01
        pred[:,2,1]=.4
        pred[:,3]=1.
        mask=torch.tensor([1.,1.,1.,0.])
        for name in ARMS:
            h=RankHead(name)
            p=h.select(pred,mask)
            self.assertEqual(p.tolist(),[0,8 if h.unrestricted else 3,2 if h.unanimous else 1,0])

    def test_traced_single_observation(self):
        for k in ("PR0","PR15"):
            h=RankHead(k)
            ctx=torch.randn(2,16,27)
            ctx[:,:,-1]=1.
            local=torch.randn(2,8,16,7)
            choices=torch.randn(2,9,256,dtype=torch.complex64)
            m=BenefitSolve(h).eval()
            with torch.no_grad():
                one=(choices[:1],ctx[:1],local[:1])
                graph=torch.jit.freeze(torch.jit.trace(m,one,check_trace=False))
                torch.testing.assert_close(graph(choices[1:],ctx[1:],local[1:]),m(choices,ctx,local)[1:])

    def test_inputs_and_permissions(self):
        self.assertEqual(len(set(design(k) for k in ARMS)),16)
        for side in b.SIDES:
            for key in ARMS:
                m=metadata(side,key)
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                self.assertEqual(m["origin"],origin(key))
                self.assertIn("/"+side+"/TC1/",m["parent"])
                self.assertTrue(m["bank"].endswith("/"+side))
                self.assertEqual(m["updates"],0 if m["reused"] else 1200)
        with patch.object(b,"read",return_value=metadata("lora","PR4")):
            for side,k in (("wisig","PR5"),("lora","PR9")):
                with self.assertRaises(ValueError):
                    run("train",side,k)
            with self.assertRaises(ValueError):
                run("predict","lora","PR7")
        with self.assertRaises(ValueError):
            run("score","lora","PR0")
        with self.assertRaises(ValueError):
            metadata("wisig","BQ0")
