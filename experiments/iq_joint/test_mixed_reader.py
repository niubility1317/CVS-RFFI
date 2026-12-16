import unittest
import torch
import mixed_reader_run as m
from panel import SCREEN_ARMS
from predict import modes


class MixedTests(unittest.TestCase):
    def test_complete_matrix_without_retraining_controls(self):
        self.assertEqual(len(m.ARMS),18)
        self.assertEqual(set(map(m.config,m.ARMS)),
                         {(r,t) for r in m.ROUTES for t in m.LOSSES}-{("n5","base"),("local","base")})
        for k in m.ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),modes("XA27"))
        with self.assertRaises(ValueError):
            m.config("MF00")
        with self.assertRaises(ValueError):
            m.run("score","lora","MF02")

    def test_each_observation_once_without_reordering(self):
        dose=torch.tensor([[2.,0.],[1.,.2],[1.,.5],[2.,.5],[2.,.5],[2.,.5]])
        mask=m.local_slots(dose,"strong")
        self.assertEqual(mask[:4].tolist(),[False,True,True,False])
        self.assertTrue(torch.equal(mask,~m.local_slots(dose,"weak")))
        for kind in ("strong","weak","random"):
            pick=m.local_slots(dose,kind)
            self.assertTrue((pick.view(-1,2).sum(1)==1).all())
            for shape in ((6,2,8),(6,6,2,8)):
                x=torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
                a=m.combine(x,x+1,pick)
                torch.testing.assert_close(a[pick],x[pick]+1)
                torch.testing.assert_close(a[~pick],x[~pick])
        with self.assertRaises(ValueError):
            m.local_slots(dose[:3],"strong")

    def test_transfer_has_no_gradient_into_detached_or_untrusted_view(self):
        h=torch.tensor([[1.,0.],[0.,1.],[0.,1.],[1.,0.],[1.,0.],[0.,1.]],requires_grad=True)
        clean=torch.tensor([[1.,0.]]*6)
        conf=torch.tensor([1.,1.,.8,.8,1.,1.])
        dose=torch.tensor([[1.,0.],[1.,.5],[1.,.5],[1.,0.],[1.,.5],[1.,.5]])
        m.guidance(h,clean,conf,dose,mode="transfer").backward()
        self.assertGreater(float(h.grad[1].norm()),0)
        self.assertEqual(float(h.grad[[0,2,3,4,5]].abs().sum()),0)
