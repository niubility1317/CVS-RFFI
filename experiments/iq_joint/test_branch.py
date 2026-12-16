import unittest
import numpy as np
import torch
from torch import nn
from branch_run import ARMS, ATTENTION, LOCKED, BranchStudy, harder_view
from action_run import objective
from many import Many
from panel import SCREEN_ARMS
from predict import modes


class BranchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(43)

    def test_harder_view_is_per_pair(self):
        h=torch.tensor([[.8,.6],[.8,.6],[.4,.6],[.9,.1]],requires_grad=True)
        teacher=torch.tensor([[1.,0.]]*4)
        trace=torch.ones(4,4,16)
        trace[0,:,12]=0
        harder_view(h,teacher,torch.ones(4),trace).backward()
        self.assertEqual(h.grad.abs().sum(1).ne(0).tolist(),[False,True,True,False])

    def test_no_extra_observation_update_and_packet_isolation(self):
        net=BranchStudy("BR5").model("AF6")
        with self.assertRaises(ValueError):
            BranchStudy("BR9")
        with self.assertRaises(ValueError):
            BranchStudy("BR4").model("AF6")
        with torch.no_grad():
            nn.init.normal_(net.path.out[-1].weight,std=.03)
            for n in (256,8192):
                x=torch.randn(2,n,dtype=torch.complex64)
                b=torch.randn_like(x)
                out,(_,_,basis)=net.path(x,torch.zeros_like(x),b,x,x,None)
                self.assertEqual(basis.shape,(2,2,n))
                torch.testing.assert_close(basis[:,0],torch.zeros_like(x))
                w,_=net.path(x[:1],torch.zeros_like(x[:1]),b[:1],x[:1],x[:1],None)
                torch.testing.assert_close(w,out[:1],rtol=2e-4,atol=3e-5)

    def test_gradient_routes_and_coverage(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(32,10)
            def forward(self,z):
                h=z[:,:16].flatten(1)
                return self.fc(h),h
        frozen=Reader().requires_grad_(False)
        base=Many("N5")
        nn.init.normal_(base.context.kernel.local[-1].weight,std=.02)
        x=torch.randn(5,256,dtype=torch.complex64)
        ids=np.repeat([0,2,3,4],2)
        data=torch.view_as_real(x)
        cache=data,*frozen(data)
        batch=(ids,x[ids],x[ids]+.2*torch.randn(8,256,dtype=x.dtype),x[ids],
               torch.zeros(8,dtype=torch.long),torch.ones(8,4,16))
        for row in ARMS:
            study=BranchStudy(row)
            model=study.model(study.arm)
            for part in ("base","context","repeat"):
                getattr(model,part).load_state_dict(getattr(base,part).state_dict(),strict=True)
            torch.testing.assert_close(model(batch[2]),base(batch[2]),atol=4e-5,rtol=1e-4)
            self.assertCountEqual([id(p) for p in model.parameters() if p.requires_grad],
                                  [id(p) for g in model.optimizer_groups() for p in g["params"]])
            student=Reader()
            for step in range(2):
                loss,_=objective(model,study.arm,frozen,torch.view_as_real,"lora",batch,
                                 cache,student,np.array([1,2]),2,alignment=study.alignment)
                loss.backward()
                self.assertTrue(loss.isfinite())
                self.assertGreater(model.path.out[-1].weight.grad.norm(),0)
                self.assertEqual(any(p.grad is not None for p in model.base.parameters()),row not in LOCKED)
                self.assertGreater(student.fc.weight.grad.norm(),0)
                if step==0:
                    with torch.no_grad():
                        model.path.out[-1].weight.add_(-.01*model.path.out[-1].weight.grad)
                    model.zero_grad(set_to_none=True)
            if row in ATTENTION:
                self.assertGreater(model.path.mix.in_proj_weight.grad.norm(),0)
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored","tuned_raw","tuned_restored"])
