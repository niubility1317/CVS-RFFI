import unittest
import numpy as np
import torch
from torch import nn
from centered_run import ARMS,CenteredStudy,CenteredRank,weaker
from action_run import objective
from panel import SCREEN_ARMS
from predict import modes
from physical_rank_run import physical_targets


class CenteredTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)

    def test_counterfactual_attenuation(self):
        s=torch.randn(4,256,dtype=torch.complex64)
        noise=.2*torch.randn_like(s)
        tags=torch.rand(4,4,16)
        tags[...,12]=(noise.abs()**2).reshape(4,4,64).mean(-1)
        y,weak=weaker(s+noise,s,tags)
        torch.testing.assert_close(weak[...,12],((y-s).abs()**2).reshape(4,4,64).mean(-1))
        a,b=physical_targets(tags,4),physical_targets(weak,4)
        torch.testing.assert_close(a[...,1]-b[...,1],torch.full_like(a[...,1],float(np.log10(4)/3)))
        torch.testing.assert_close(a[...,[0,2,3]],b[...,[0,2,3]])

    def test_quiet_reference_and_split(self):
        q=torch.zeros(5,4,4)
        q[...,0]=torch.rand(5,4)
        q[...,1]=-2.
        for split in (False,True):
            path=CenteredRank(8,4,split=split,attenuate=False)
            c=path.factors(q)
            if split:
                torch.testing.assert_close(c[:,:4],torch.ones_like(c[:,:4]))
            torch.testing.assert_close(c[:,4 if split else 0:],torch.zeros_like(c[:,4 if split else 0:]))
        q[...,0]=0.
        q[...,1]=-2./3
        before=path.factors(q)
        path.attenuate=True
        torch.testing.assert_close(path.factors(q)[:,4:],before[:,4:]*.5)

    def test_adapter_training_respects_frozen_g_and_single_input(self):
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
            study=CenteredStudy(row)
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
