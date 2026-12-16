import unittest
import numpy as np
import torch
from torch import nn
from noise_action_run import ARMS,LocalStudy,oracle_fraction,projected_action,centered
from action_run import objective
from panel import SCREEN_ARMS
from predict import modes
from physical_rank_run import physical_targets


class LocalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(20)

    def test_oracle_is_bounded_per_packet_and_detached(self):
        delta=torch.tensor([[-1.,1.]]*4,requires_grad=True)
        target=torch.tensor([[5.5,6.5],[1.,-1.],[-3.,3.],[5.,5.]])
        rho=oracle_fraction(delta,target)
        torch.testing.assert_close(rho[:,0],torch.tensor([.5,0.,1.,0.]))
        self.assertFalse(rho.requires_grad)
        torch.testing.assert_close(oracle_fraction(0*delta,target),torch.zeros_like(rho))
        torch.testing.assert_close(centered(target).mean(1),torch.zeros(4))

    def test_complex_projection_and_null_basis(self):
        v=torch.randn(3,256,dtype=torch.complex64)
        basis=torch.stack((v,1j*v,v,torch.zeros_like(v)),1)
        cap=torch.tensor([.45,.25,.35,.12])
        out=projected_action(basis,.1j*v,cap)
        torch.testing.assert_close(out,.1j*v/1.06,atol=5.e-5,rtol=5.e-5)
        torch.testing.assert_close(projected_action(0*basis,v,cap),torch.zeros_like(v))
        torch.testing.assert_close(projected_action(basis,1j*v,cap),.25j*v,atol=5.e-5,rtol=5.e-5)

    def test_full_length_and_control(self):
        with self.assertRaises(ValueError):
            LocalStudy("DC1")
        x=torch.randn(2,8192,dtype=torch.complex64)
        for row in ("NA13","NA15"):
            g=LocalStudy(row).model("AF0")
            groups=g.optimizer_groups()
            active=[id(p) for h in groups for p in h["params"]]
            self.assertCountEqual(active,[id(p) for p in g.parameters() if p.requires_grad])
            with torch.no_grad():
                torch.testing.assert_close(g(x),g(x,omit="path"))
                if row=="NA13":
                    g.path.actions.head.weight.normal_(std=.04)
                    q,d=g.path.states(x,x)
                    self.assertEqual(q.shape,(2,128,4))
                    torch.testing.assert_close(q[...,1].mean(1,keepdim=True),d[0])
                    torch.testing.assert_close(g(x[:1]),g(x)[:1],atol=2e-5,rtol=1e-4)
                    torch.testing.assert_close(g(x,omit="actions"),g(x,omit="path"))

    def test_training_respects_frozen_g_and_current_packet(self):
        class Ref(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(32,10)
            def forward(self,x):
                h=x[:,:16].flatten(1)
                return self.fc(h),h
        ref=Ref().requires_grad_(False)
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        z=x[ids]
        batch=(ids,z,z+.3*torch.randn_like(z),z,torch.zeros(8,dtype=torch.long),torch.rand(8,4,16))
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for i,row in enumerate(ARMS):
            study=LocalStudy(row)
            self.assertEqual(study.strategy,"fresh" if i%2 else "uniform")
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(len(modes(row)),4)
            net=study.model("AF0")
            with torch.no_grad():
                net.context.kernel.decode[-1].weight.normal_(std=.025)
            loss,_=objective(net,study.arm,ref,torch.view_as_real,"lora",batch,cache,Ref(),np.array([2,1]),2)
            loss.backward()
            self.assertTrue(loss.isfinite())
            study.check_gradient(net)
            self.assertTrue(all(p.grad is None for p in net.context.parameters()))
            with torch.no_grad():
                net.path.up.weight.normal_(std=.04)
                packet=batch[2]
                torch.testing.assert_close(net(packet[:1]),net(packet)[:1],atol=2e-5,rtol=1e-4)
