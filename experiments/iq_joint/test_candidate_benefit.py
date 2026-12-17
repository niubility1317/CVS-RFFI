import unittest
from unittest.mock import patch

import torch
import bindings as b
from candidate_benefit import ARMS,Benefits,utility,choose,describe,loss,origin
from candidate_benefit_run import metadata,run
from panel import SCREEN_ARMS
from predict import modes


class CandidateTest(unittest.TestCase):
    def test_direction_and_missing_labels(self):
        high=torch.tensor([4.,-4.])
        low=-high
        points=torch.stack([high,high,low]).repeat(2,1,1)
        f=utility(points,torch.stack((high,low)))
        torch.testing.assert_close(f[:,0],torch.zeros(2,4))
        self.assertGreater(f[0,1,1],.7)
        self.assertGreater(f[0,1,3],.9)
        self.assertGreater(f[1,1,0],.7)
        self.assertGreater(f[1,1,2],.9)

    def test_choice_and_loss_isolation(self):
        ctx=torch.randn(5,16,27)
        ctx[:,:,26]=0.
        local=torch.randn(5,8,16,7)
        targets=torch.rand(5,8,4)
        for key in ARMS:
            head=Benefits(key)
            value=head(ctx,local)
            y=loss(value,targets,torch.arange(5))
            g=torch.autograd.grad(y,value)[0]
            self.assertEqual(g[range(5),range(5)].abs().sum().item(),0.)
            self.assertGreater(g.abs().sum().item(),0.)
            with torch.no_grad():
                self.assertEqual(head.choice(ctx,local)[0],head.choice(ctx[:1],local[:1])[0])
                if head.hold:
                    self.assertEqual(int(head.choice(ctx,local).sum()),0)
        signals=torch.randn(5,9,256,dtype=torch.complex64)
        select=torch.tensor([0,2,7,4,8])
        torch.testing.assert_close(choose(signals,select),signals[range(5),select])

    def test_waveform_measurements(self):
        for n in (256,8192):
            pts=torch.randn(3,9,n,dtype=torch.complex64)
            pts[0,1]=pts[0,0]
            w=torch.randn(3,4,n,dtype=torch.complex64)
            w[:,3]=pts[:,0]
            ctx,local=describe(pts,w,torch.rand(3,1,2),torch.zeros(3,1,1),torch.rand(3,16,24))
            self.assertEqual(ctx.shape,(3,16,27))
            self.assertEqual(local.shape,(3,8,16,7))
            self.assertTrue(local.isfinite().all())

    def test_replica_and_stage_permissions(self):
        for side in b.SIDES:
            for k in ARMS:
                m=metadata(side,k)
                self.assertIn(k,SCREEN_ARMS)
                self.assertEqual(modes(k),["raw","restored"])
                self.assertEqual(m["updates"],1200 if origin(k)==k else 0)
                self.assertTrue(m["parent"].endswith("/"+side+"/TC1/final.pt"))
                self.assertTrue(m["editors"].endswith("/"+side))
        with patch.object(b,"read",return_value=metadata("wisig","BQ2")):
            with self.assertRaises(ValueError):
                run("train","lora","BQ3")
            with self.assertRaises(ValueError):
                run("predict","wisig","BQ3")
        with self.assertRaises(ValueError):
            run("score","lora","BQ2")
        with self.assertRaises(ValueError):
            metadata("wisig","TR6")
