import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import student_run as st
from branch_run import harder_view
from predict import modes
from panel import SCREEN_ARMS


class StudentReplayTests(unittest.TestCase):
    def test_pair_exactly_one_original_without_crossing_packets(self):
        idx=torch.arange(8000).reshape(-1,1)
        raw=1+idx
        restored=-raw
        mixed=st.mixture(raw,restored,st.SEED)
        self.assertTrue(torch.equal(mixed.abs(),raw))
        self.assertTrue((mixed.view(-1,2).gt(0).sum(1)==1).all())
        torch.testing.assert_close(st.mixture(raw,restored,st.SEED),mixed)
        with self.assertRaises(ValueError):
            st.mixture(raw[:-1],restored[:-1],st.SEED)

    def test_reject_bad_side_and_broken_pairs(self):
        with patch.dict(st.STEPS,{"wisig":1}):
            cache=dict(meta=st.meta("wisig",Path("W"),Path("N5")),
                       ids=torch.arange(48).repeat_interleave(2),
                       raw=torch.zeros(96,2,256),restored=torch.ones(96,2,256),dose=torch.rand(96,2))
            st.validate(cache,"wisig",Path("W"),Path("N5"))
            for side,parent in (("lora","N5"),("wisig","AX8")):
                with self.assertRaises(ValueError):
                    st.validate(cache,side,Path("W"),Path(parent))
            cache["ids"][1]+=1
            with self.assertRaises(ValueError):
                st.validate(cache,"wisig",Path("W"),Path("N5"))

    def test_paired_features_and_backprop_same_as_live(self):
        class Reader(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=torch.nn.Linear(32,10)
            def forward(self,x):
                return self.fc(x),x
        teacher=Reader().requires_grad_(False)
        model=Reader()
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,32)[ids]
        y=x+.1*torch.randn_like(x)
        trace=torch.rand(8,4,16)
        scores,h=teacher(x)
        args=("AF6",model,y,"lora",x,scores,h,ids,np.array([2,3]),2)
        grads=[]
        for fn,ref in ((harder_view,trace),(st.paired_distance,trace[...,11:13].mean(1))):
            model.zero_grad(set_to_none=True)
            value=st.student_loss(*args,alignment=fn,trace=ref)
            value.backward()
            grads.append((value.detach(),model.fc.weight.grad.clone()))
        torch.testing.assert_close(grads[0],grads[1])
        for row in st.ARMS:
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored","tuned_raw","tuned_restored"])
            self.assertEqual(st.hyper(row),8e-6 if int(row[-1])%2 else 2e-6)
        with self.assertRaises(ValueError):
            st.run("train","lora","ST8")
