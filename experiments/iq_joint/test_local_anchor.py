import unittest
import numpy as np
import torch
from torch import nn
from action_run import objective
from local_anchor_run import ARMS, AnchorStudy, config
from panel import SCREEN_ARMS
from predict import modes


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Linear(32,10)

    def forward(self,x):
        h=x[:,:16].flatten(1)
        return self.head(h),h


class TransferTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(ARMS),10)
        self.assertEqual(len(set(map(config,ARMS))),10)
        for i,row in enumerate(ARMS):
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),modes("XA27"))
            study=AnchorStudy(row)
            self.assertEqual(study.strategy,"fresh" if i%2 else "uniform")
            self.assertEqual(study.partner,"RS5" if i%2 else "RS1")
            self.assertEqual(study.anchor,(i//2)%2==0)
        with self.assertRaises(ValueError):
            AnchorStudy("NA13")

    def test_gradients_and_freeze(self):
        torch.set_num_threads(2)
        torch.manual_seed(154)
        ref=Readout().requires_grad_(False)
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        physical=x[ids]
        batch=(ids,physical,physical+.3*torch.randn_like(physical),physical,
               torch.zeros(8,dtype=torch.long),torch.rand(8,4,16))
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for row in ARMS[::2]:
            study=AnchorStudy(row)
            g=study.model("AF0")
            target=[id(p) for p in g.parameters() if p.requires_grad]
            self.assertCountEqual([id(p) for z in g.optimizer_groups() for p in z["params"]],target)
            with torch.no_grad():
                g.context.kernel.decode[-1].weight.normal_(std=.025)
            student=Readout()
            study.clean_backward(g,ref,student,torch.view_as_real,"lora",batch,cache)
            self.assertEqual(student.head.weight.grad is not None,study.anchor)
            loss,_=objective(g,study.arm,ref,torch.view_as_real,"lora",batch,cache,student,np.array([2,1]),2)
            loss.backward()
            self.assertTrue(loss.isfinite())
            study.check_gradient(g)
            self.assertEqual(any(p.grad is not None for p in g.base.parameters()),study.scope=="full")
            self.assertEqual(any(p.grad is not None for p in g.context.parameters()),study.scope!="frozen")
            self.assertTrue(all(p.grad is None for p in ref.parameters()))
