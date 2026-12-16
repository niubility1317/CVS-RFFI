import unittest
import numpy as np
import torch
from unittest.mock import patch

from test_local_anchor import Readout
import unified_g_run as u
from predict import modes
from panel import SCREEN_ARMS


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(56)

    def test_matrix_no_student_no_truth(self):
        self.assertEqual(len(u.ARMS),20)
        for i,row in enumerate(u.ARMS):
            study=u.UnifiedStudy(row)
            self.assertEqual(study.strategy,"fresh" if i%2 else "uniform")
            self.assertEqual(modes(row),["raw","restored"])
            self.assertIn(row,SCREEN_ARMS)
            self.assertNotIn(study.arm,u.first.TUNED)
            self.assertNotIn(study.arm,u.first.SUPERVISED)
        with self.assertRaises(ValueError):
            u.UnifiedStudy("AC01")
        with self.assertRaises(ValueError):
            u.run("score","lora","UG00")

    def test_unfreeze_and_transfer(self):
        study=u.UnifiedStudy("UG19")
        g=study.model("AF0")
        groups=g.optimizer_groups()
        self.assertCountEqual([id(p) for group in groups for p in group["params"]],
                              [id(p) for p in g.parameters() if p.requires_grad])
        for step,expected in [(1,False),(627,True)]:
            self.assertEqual(study.at_step(step,3134),"AF0")
            self.assertTrue(all(p.requires_grad==expected for p in g.base.parameters()))
            self.assertTrue(all(p.requires_grad for p in g.path.parameters()))
        with torch.no_grad():
            for n in (256,8192):
                y=torch.randn(2,n,dtype=torch.complex64)
                torch.testing.assert_close(g(y),g(y,omit="path"))
            g.path.transfer.emit[-1].weight.normal_(std=.1)
            torch.testing.assert_close(g(y[:1]),g(y)[:1],rtol=1.e-4,atol=2.e-5)
            self.assertGreater(float((g(y)-g(y,omit="transfer")).abs().mean()),0)

    def test_only_restorer_learns(self):
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        physical=x[ids]
        batch=(ids,physical,physical+.3*torch.randn_like(physical),physical,
               torch.zeros(8,dtype=torch.long),torch.rand(8,4,16))
        ref=Readout().requires_grad_(False)
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for row in ("UG00","UG03","UG08","UG13","UG19"):
            study=u.UnifiedStudy(row)
            g=study.model("AF0")
            with torch.no_grad():
                g.context.kernel.decode[-1].weight.normal_(std=.025)
            key=study.at_step(1,8300)
            study.clean_backward(g,ref,None,torch.view_as_real,"lora",batch,cache)
            with patch.object(u.first,"student_loss",side_effect=AssertionError):
                value,_=u.first.objective(g,key,ref,torch.view_as_real,"lora",batch,cache,
                                          alignment=study.alignment)
            value.backward()
            self.assertTrue(value.isfinite())
            study.check_gradient(g)
            self.assertTrue(all(p.grad is None for p in ref.parameters()))
