import unittest
import numpy as np
import torch
import locked_factorial_run as trial
from hard_replay import Replay
from test_local_anchor import Readout
from panel import SCREEN_ARMS
from predict import modes


class LockedTests(unittest.TestCase):
    def test_uniform_replacement_keeps_every_packet_scene_and_clean_position(self):
        for s,n,nl,half in (("lora",240,60,8),("wisig",240,60,48)):
            def make(draw):
                return Replay(np.arange(n)^1,nl,s,1234,None,draw,levels=np.arange(n)//2%3,extra=1)
            old,new=make("uniform"),make("balanced_new")
            for _ in range(350):
                i,a=old.choose(half)
                j,c=new.choose(half)
                np.testing.assert_array_equal(i,j)
                np.testing.assert_array_equal(a<0,c<0)
                np.testing.assert_array_equal(old.scenes[i,a],new.scenes[j,c])
                self.assertTrue(np.all((a==c)|(c>=12)))
            self.assertGreater(new.seen[:,12:].sum(),0)
            self.assertLessEqual(new.seen[:,12:].max(),1)
            for role in ("L","U"):
                self.assertEqual(old.coverage()[role]["scenes"],new.coverage()[role]["scenes"])

    def test_two_controls_reused(self):
        cases=set()
        for row in trial.ARMS:
            study=trial.LockedStudy(row)
            self.assertEqual(study.arm,"AF0")
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored"])
            cases.add((study.strategy,study.physical_reference))
        cases.update([("uniform",False),("fresh",False)])
        self.assertEqual(len(cases),8)
        with self.assertRaises(ValueError):
            trial.LockedStudy("UG16")

    def test_teacher_fixed_and_reference_detached(self):
        study=trial.LockedStudy("RV3")
        ref=Readout().eval().requires_grad_(False)
        study.begin_reader(ref)
        x=torch.randn(8,256,dtype=torch.complex64,requires_grad=True)
        z=torch.randn_like(x,requires_grad=True)
        signal=torch.randn_like(x,requires_grad=True)
        offset=torch.arange(8)%2
        batch=(None,x,None,signal,offset,None)
        pred=ref(torch.view_as_real(z))[0]
        t=torch.rand_like(pred,requires_grad=True)
        value=study.objectives(ref,torch.view_as_real,"lora",batch,t,pred,z,0.)
        value.backward()
        self.assertGreater(z.grad.norm().item(),0.)
        self.assertIsNone(signal.grad)
        self.assertIsNone(x.grad)
        self.assertIsNone(t.grad)
        study.end_reader(ref)
