import unittest
import numpy as np
import torch
from observable_run import ARMS, TwoVisits, STEPS, Observable, QualityFilter, stage, directed, objective, SEED
from predict import modes
from many import Many


class ObservableTests(unittest.TestCase):
    def test_direction_and_invalid_peer(self):
        # First has higher quality, second has higher quality, third is noisy but closer.
        h=torch.tensor([[1.,0.],[.6,.8],[.6,.8],[1.,0.],[.6,.8],[1.,0.]],requires_grad=True)
        h0=torch.tensor([[1.,0.]]).expand(6,-1)
        tr=torch.ones(6,4,16)
        tr[[0,3,4],:,12]=0
        directed(h,h0,torch.ones(6),tr).backward()
        self.assertEqual(h.grad.abs().sum(1).ne(0).tolist(),[False,True,True,False,False,False])

    def test_matched_coverage(self):
        for side,n,nl,half in [("wisig",62700,6300,48),("lora",27700,2800,8)]:
            sampler=TwoVisits(np.arange(n)^1,nl,side,True,extra=1,seed=SEED)
            for _ in range(STEPS[side]):
                sampler.plan(half)
            sampler.validate_coverage(sampler.coverage())
            self.assertEqual(sampler.coverage()["U"]["min_views"],3)

    def test_phase_covariance(self):
        torch.set_num_threads(2)
        net=QualityFilter()
        torch.nn.init.normal_(net.transfer[-1].weight,std=.03)
        y=torch.randn(3,256,dtype=torch.complex64)
        s=y+.1*torch.randn_like(y)
        a,state=net(y,s)
        z,other=net(1j*y,1j*s)
        torch.testing.assert_close(z,1j*a,atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(other,state,atol=2e-5,rtol=1e-4)

    def test_single_packet_and_staged_updates(self):
        torch.set_num_threads(2)
        class Reader(torch.nn.Module):
            def forward(self,x):
                h=x[:,:16].flatten(1)
                return h[:,:10],h
        x=torch.randn(2,256,dtype=torch.complex64)
        y=x.repeat_interleave(2,dim=0)
        ref=Reader()
        ground=torch.view_as_real(x)
        targets=(ground,*ref(ground))
        m=Observable("O7")
        base=Many("N5")
        base.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith("path.")},strict=True)
        torch.testing.assert_close(base(y),m(y))
        groups=m.optimizer_groups()
        self.assertCountEqual([id(p) for g in groups for p in g["params"]],[id(p) for p in m.parameters()])
        for step in (1,21):
            stage(m,step,100)
            m.zero_grad(set_to_none=True)
            val,_=objective(m,"O7",ref,torch.view_as_real,y,y+.1*torch.randn_like(y),y,
                torch.zeros(4,dtype=torch.long),torch.rand(4,4,16),torch.tensor([0,0,1,1]),"lora",targets)
            val.backward()
            self.assertTrue(val.isfinite())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.path.parameters()))
            self.assertEqual(any(p.grad is not None for p in m.base.parameters()),step==21)
        with torch.no_grad():
            m.path.transfer[-1].weight.normal_(std=.01)
            torch.testing.assert_close(m(y[:1]),m(y)[:1],atol=2e-5,rtol=1e-4)
        for a in ARMS:
            self.assertEqual(modes(a),["raw","restored"])
