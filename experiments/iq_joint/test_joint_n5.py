import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
import bindings as b
from joint_n5_run import labelled,objective,ARMS,UPDATE_F,UPDATE_G
from predict import modes
from score import validate


class JointN5Tests(unittest.TestCase):
    def test_reject_u_truth_and_wrong_ratio(self):
        ids=np.array([0,0,2,2,3,3,4,4])
        with self.assertRaises(ValueError):
            labelled(ids,np.arange(5),2,"cpu")
        with self.assertRaises(ValueError):
            labelled(np.zeros(8,int),np.arange(2),2,"cpu")
        L,U,truth=labelled(ids,np.arange(2),2,"cpu")
        self.assertEqual((L,len(U),truth.tolist()),([0,1],6,[0,0]))

    def test_training_roles_and_stop_gradient(self):
        class Restorer(nn.Module):
            def __init__(self):
                super().__init__()
                self.a=nn.Parameter(torch.tensor(.98))
            def forward(self,y,aux):
                return y*self.a,y*self.a,None
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(64,10)
            def forward(self,x):
                h=x.flatten(1)
                return self.fc(h),h
        torch.manual_seed(4)
        ids=np.repeat(np.array([0,2,3,4]),2)
        labels=np.array([1,4])
        x=torch.randn(5,32,dtype=torch.complex64)
        z=x[ids]
        batch=ids,z,z+.1*torch.randn_like(z),z,torch.zeros(8,dtype=torch.long)
        ref=Reader().requires_grad_(False)
        ground=torch.view_as_real(x)
        cache=(ground,*ref(ground))
        grads={}
        for a in ARMS:
            model=Restorer().requires_grad_(a in UPDATE_G)
            f=Reader().requires_grad_(a in UPDATE_F)
            f.load_state_dict(ref.state_dict())
            value,keep=objective(a,"lora",model,ref,f,torch.view_as_real,batch,cache,labels,2)
            value.backward()
            self.assertEqual(len(keep),6)
            self.assertEqual(model.a.grad is not None,a in UPDATE_G)
            self.assertEqual(f.fc.weight.grad is not None,a in UPDATE_F)
            self.assertTrue(value.isfinite())
            grads[a]=model.a.grad
            self.assertEqual(modes(a),["raw","restored","tuned_raw","tuned_restored"])
        torch.testing.assert_close(grads["JT1"],grads["JT3"])
        self.assertGreater(abs(float(grads["JT3"]-grads["JT5"])),1e-6)
        self.assertIsNone(ref.fc.weight.grad)

    def test_no_partial_readout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            b.save(folder/"complete.json",dict(truth_read=False,side="lora",arm="JT3",
                   modes=["raw","restored"],views=list(b.VIEWS)))
            with self.assertRaises(ValueError):
                validate(folder,"lora","JT3",{})
