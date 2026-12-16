import unittest
import numpy as np
import torch
from torch import nn
from panel import SCREEN_ARMS
from predict import modes
from test_local_anchor import Readout
import frozen_guide_run as fg


class FrozenGuideTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(57)

    def test_projection_in_complex_blocks(self):
        z=torch.randn(3,256,dtype=torch.complex64,requires_grad=True)
        truth=torch.randn_like(z)
        truth[0,:64]=z.detach()[0,:64]
        direction=torch.randn_like(z)
        v=(z*direction.conj()).real.sum()
        new=fg.limit_conflict(v,z,truth)
        torch.testing.assert_close(v,new)
        out=torch.autograd.grad(new,z)[0]
        dot=(out*(z-truth).conj()).real.reshape(3,4,64).sum(-1)
        self.assertGreaterEqual(float(dot.detach().min()),-5.e-6)
        before=(direction*(z-truth).conj()).real.reshape(3,4,64).sum(-1)
        torch.testing.assert_close(dot,before.clamp_min(0),rtol=1.e-5,atol=5.e-6)
        torch.testing.assert_close(out[0,:64],direction[0,:64])

    def test_confident_correct_and_missed_cases(self):
        pred=torch.tensor([[0.,.4],[0.,.6],[.1,-.1]],requires_grad=True)
        old=torch.tensor([[4.,.1],[.2,.5],[2.,1.]])
        teacher=torch.tensor([[5.,0.],[4.,0.],[.6,0.]])
        for mode,rows in [(0,[0]),(1,[1]),(2,[0,1])]:
            grads=torch.autograd.grad(fg.selective(pred,old,teacher,mode),pred)[0]
            self.assertEqual(grads.abs().sum(1).nonzero().flatten().tolist(),rows)

    def test_guard_includes_running_statistics(self):
        study=fg.FrozenStudy("FG01")
        reader=nn.BatchNorm1d(4).eval().requires_grad_(False)
        study.begin_reader(reader)
        reader.running_mean.add_(1)
        with self.assertRaises(ValueError):
            study.end_reader(reader)
        with self.assertRaises(ValueError):
            study.begin_reader(reader.train())

    def test_end_to_end_without_labels_or_trainable_pamf(self):
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        physical=x[ids]
        batch=(ids,physical,physical+.25*torch.randn_like(physical),physical,
               torch.zeros(8,dtype=torch.long),torch.rand(8,4,16))
        ref=Readout().eval().requires_grad_(False)
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for i,row in enumerate(fg.ARMS):
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored"])
            study=fg.FrozenStudy(row)
            self.assertEqual(study.strategy,"fresh" if i%2 else "uniform")
            self.assertNotIn(study.arm,fg.first.TUNED)
            if row not in ("FG00","FG03","FG08","FG11"):
                continue
            study.begin_reader(ref)
            net=study.model("AF0")
            study.prior=nn.Identity()
            with torch.no_grad():
                net.context.kernel.decode[-1].weight.normal_(std=.025)
            key=study.at_step(1,8300)
            study.clean_backward(net,ref,None,torch.view_as_real,"lora",batch,cache)
            val,_=fg.first.objective(net,key,ref,torch.view_as_real,"lora",batch,cache,
                                  alignment=study.alignment,objectives=study.objectives)
            val.backward()
            self.assertTrue(val.isfinite())
            study.check_gradient(net)
            study.end_reader(ref)
