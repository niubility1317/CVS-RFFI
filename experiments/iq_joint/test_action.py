import unittest
import numpy as np
import torch
from torch import nn
from action_n5 import ActionN5, ActionHead, ARMS, protect, action_target
from action_run import objective, student_loss, run
from panel import ACTION_TUNED, ACTION_CONTROLS, SCREEN_ARMS
from predict import modes
from many import Many


class ActionTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)

    def test_physical_alignment_and_collinear_directions(self):
        x=torch.ones(3,256,dtype=torch.complex64)
        b=torch.stack((x,1j*x,x),1)
        tr=torch.ones(3,4,16)
        tr[2,:,12]=0
        cap=torch.full((3,),.5)
        g=action_target(x,b,1.4*x,x+.3j*x,torch.tensor([1,0,1]),tr,cap)
        self.assertTrue(g.isfinite().all())
        self.assertGreater(g[0,:,0].min(),.15)
        self.assertGreater(g[1,:,1].min(),.2)
        torch.testing.assert_close(g[0,:,1],torch.zeros(4))
        torch.testing.assert_close(g[1,:,0],torch.zeros(4))
        torch.testing.assert_close(g[2],torch.zeros_like(g[2]))

    def test_guard_controls_the_teacher_direction(self):
        cap=torch.tensor([.5,.5,.5,.15,.15])
        a,b=(torch.empty(12,4,5).uniform_(-1,1)*cap for _ in range(2))
        d=torch.randn_like(a)
        d[0]=0.
        t=protect(a,b,d,cap)
        self.assertTrue((t.abs()<=cap+1e-6).all())
        self.assertLess(float(((t-a)*d).sum(-1).max()),1e-6)
        torch.testing.assert_close(t[0],b[0])

    def test_phase_and_packet_isolation(self):
        h=ActionHead(5)
        nn.init.normal_(h.out[-1].weight,std=.06)
        values=[torch.randn(3,256,dtype=torch.complex64) for _ in range(5)]
        timing=torch.randn(3,2)
        z,state=h(*values,timing)
        w,other=h(*[1j*v[:1] for v in values],timing[:1])
        torch.testing.assert_close(w,1j*z[:1],atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(other[0],state[0][:1],atol=2e-5,rtol=1e-4)

    def test_explicit_reader_and_stop_gradient(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(16,10)
            def forward(self,x):
                return self.fc(x),x
        m=Reader()
        ids=np.repeat([0,2,3,4],2)
        ground=torch.randn(8,16)
        teacher,h=m(ground)
        for arm in ACTION_TUNED+ACTION_CONTROLS:
            m.zero_grad(set_to_none=True)
            x=torch.randn(8,16,requires_grad=True)
            loss=student_loss(arm,m,x,"lora",ground,teacher.detach(),h,ids,np.array([1,2]),2)
            loss.backward()
            self.assertEqual(x.grad is None,arm in ("AF6","AF8"))
            self.assertGreater(m.fc.weight.grad.norm(),0)
        with self.assertRaises(ValueError):
            student_loss("AF7",m,x,"lora",ground,teacher,h,ids,np.arange(5),2)

    def test_end_to_end_actions(self):
        class Reader(nn.Module):
            def forward(self,x):
                h=x[:,:16].flatten(1)
                return h[:,:10],h
        base=Many("N5")
        # A trained parent has nonzero updates. Scratch kernels are exactly zero.
        nn.init.normal_(base.context.kernel.local[-1].weight,std=.025)
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        clean=x[ids]
        signal=clean*.95
        y=signal+.2*torch.randn_like(clean)
        cache=(torch.view_as_real(x),*Reader()(torch.view_as_real(x)))
        tr=torch.ones(8,4,16)
        for arm in ARMS:
            net=ActionN5(arm)
            for key in ("base","repeat","context"):
                getattr(net,key).load_state_dict(getattr(base,key).state_dict(),strict=True)
            self.assertIn(arm,SCREEN_ARMS)
            self.assertEqual(len(modes(arm)),4 if arm in ACTION_TUNED else 2)
            torch.testing.assert_close(net(y),base(y))
            loss,_=objective(net,arm,Reader(),torch.view_as_real,"lora",
                (ids,clean,y,signal,torch.zeros(8,dtype=torch.long),tr),
                cache,Reader(),np.array([1,2]),2)
            loss.backward()
            self.assertTrue(loss.isfinite())
            if net.path is not None:
                self.assertGreater(net.path.out[-1].weight.grad.norm(),0)
            self.assertCountEqual([id(p) for p in net.parameters()],
                                  [id(p) for group in net.optimizer_groups() for p in group["params"]])
        for row in [("other","AF1"),("lora","AF8")]:
            with self.assertRaises(ValueError):
                run("predict",*row)
