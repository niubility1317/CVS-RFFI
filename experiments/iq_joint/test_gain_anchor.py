import unittest
import numpy as np
import torch
from torch import nn
from gain_anchor_run import AnchorStudy, UnitN5, ARMS, CLEAN_F, CLEAN_G
from predict import modes
from panel import SCREEN_ARMS


class AnchorTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(37)

    def test_phase_and_controls(self):
        for row in ARMS:
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored","tuned_raw","tuned_restored"])
            s=AnchorStudy(row)
            for n in (3134,8300):
                keys=[s.at_step(i,n) for i in range(1,n+1)]
                self.assertEqual(sum(x=="AF7" for x in keys),s.feedback_steps(n))
                if row=="AX6":
                    self.assertEqual(keys[n//2-1:n//2+1],["AF6","AF7"])
        with self.assertRaises(ValueError):
            AnchorStudy("AX0")

    def test_repeats_keep_the_requested_schedule_and_separate_outputs(self):
        from unittest.mock import patch
        import gain_repeats_run as repeats
        for name in ("AX1","AX2A","AF6B","AX9C"):
            with self.assertRaises(ValueError):
                repeats.run("train","wisig",name)
        with patch.object(repeats.first,"run") as call:
            for row in repeats.ARMS:
                repeats.run("predict","lora",row)
                study=call.call_args.kwargs["study"]
                self.assertEqual(call.call_args.kwargs["seed"],2026121682+int(row.endswith("C")))
                self.assertEqual(call.call_args.kwargs["row"],row)
                self.assertEqual(study.row,row[:-1])
                self.assertEqual(study.arm,AnchorStudy(row[:-1]).arm)
                self.assertEqual(modes(row),modes(row[:-1]))
                self.assertIn(row,SCREEN_ARMS)

    def test_independent_clean_gradients(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer=nn.Linear(32,10)
            def forward(self,x):
                h=x.flatten(1)
                return self.layer(h),h
        ref=Reader().requires_grad_(False)
        x=torch.randn(4,16,dtype=torch.complex64)
        f=torch.view_as_real(x)
        cache=(f,*ref(f))
        batch=(np.repeat([2,0,3,1],2),x[[2,0,3,1]].repeat_interleave(2,0))
        for row in ARMS:
            g=nn.Sequential(nn.Identity())
            w=nn.Parameter(torch.tensor(.91))
            student=Reader()
            AnchorStudy(row).clean_backward(lambda v:g(v)*w,ref,student,torch.view_as_real,
                                           "lora",batch,cache)
            self.assertEqual(w.grad is not None,row in CLEAN_G)
            self.assertEqual(student.layer.weight.grad is not None,row in CLEAN_F)

    def test_gain_and_no_batch_dependence(self):
        net=UnitN5("AF7").eval()
        nn.init.normal_(net.path.out[-1].weight,std=.04)
        for n in (256,8192):
            x=torch.randn(2,n,dtype=torch.complex64)
            gain=torch.tensor([[.83],[1.25]])
            with torch.no_grad():
                base=net(x,aux=True)
                z,signal,timing=net(x*gain,aux=True)
                torch.testing.assert_close(z/gain,base[0],atol=3e-5,rtol=2e-4)
                torch.testing.assert_close(signal/gain,base[1],atol=3e-5,rtol=2e-4)
                torch.testing.assert_close(timing,base[2],atol=3e-5,rtol=2e-4)
                torch.testing.assert_close(net(x[:1]),base[0][:1],atol=3e-5,rtol=2e-4)
