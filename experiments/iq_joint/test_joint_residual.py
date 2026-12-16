import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import joint_residual_run as trial
from hard_replay import Replay
from panel import SCREEN_ARMS
from predict import modes
from residual_fit import system, correlations, correction, LIMITS
from test_local_anchor import Readout
from twin_replay import TwinReplay, add_independent_noise


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(59)

    def test_matched_scene_totals_and_mates(self):
        for side,half in (("wisig",48),("lora",8)):
            kw=dict(levels=np.arange(240)//2%3,extra=1)
            args=np.arange(240)^1,60,side,1234,None
            original=Replay(*args,"uniform",**kw)
            other=TwinReplay(*args,350,half,**kw)
            for _ in range(350):
                ids,old=original.choose(half)
                j,new=other.choose(half)
                np.testing.assert_array_equal(j,ids)
                np.testing.assert_array_equal(old<0,new<0)
                np.testing.assert_array_equal(new[:half],new[half:])
                np.testing.assert_array_equal(new[::2]==new[1::2],other.active)
            baseline,actual=original.coverage(),other.coverage()
            for role in ("L","U"):
                for key in ("packets","clean","corrupt","scenes"):
                    self.assertEqual(actual[role][key],baseline[role][key])
                self.assertGreater(actual[role]["noise_twins"],0)

    def test_redraw_changes_only_eligible_noise_and_updates_trace(self):
        y=torch.randn(8,256,dtype=torch.complex64)
        s=torch.randn_like(y)
        old=y.clone()
        tag=torch.zeros(8,4,16)
        tag[...,12]=(y-s).abs().square().reshape(8,4,64).mean(-1)
        add_independent_noise(y,s,tag,torch.tensor([True,False,True,False]),torch.Generator())
        self.assertEqual((y!=old).any(1).nonzero().flatten().tolist(),[1,5])
        torch.testing.assert_close(tag[...,12],(y-s).abs().square().reshape(8,4,64).mean(-1))

    def test_collinear_and_zero_directions(self):
        x=torch.ones(2,256,dtype=torch.complex64)
        basis=x[:,None].expand(-1,4,-1)
        parts=system(x,x,None,(None,None,x,basis,None))
        rhs=correlations(parts[2],x*.05)
        errors=[]
        for kind in ("diagonal","joint"):
            out=correction(parts,rhs,torch.tensor(LIMITS),kind)
            self.assertTrue(out.isfinite().all())
            errors.append((out-.05).abs().mean().item())
        self.assertLess(errors[1],errors[0])

    def test_frozen_pamf_and_single_input(self):
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        t=x[ids]
        batch=ids,t,t+.25*torch.randn_like(t),t,torch.zeros(8,dtype=torch.long),torch.rand(8,4,16)
        ref=Readout().eval().requires_grad_(False)
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for row in trial.ARMS:
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(modes(row),["raw","restored"])
            study=trial.ResidualStudy(row)
            self.assertNotIn(study.arm,trial.first.TUNED)
            study.begin_reader(ref)
            net=study.model("AF0")
            self.assertCountEqual([id(p) for group in net.optimizer_groups() for p in group["params"]],
                                  [id(p) for p in net.parameters() if p.requires_grad])
            study.prior=nn.Identity()
            study.sampler=SimpleNamespace(twins=torch.tensor([True,False,True,False]))
            with torch.no_grad():
                net.context.kernel.decode[-1].weight.normal_(std=.025)
            key=study.at_step(1,8300)
            loss,_=trial.first.objective(net,key,ref,torch.view_as_real,"lora",batch,cache,
                                        alignment=study.alignment,objectives=study.objectives)
            loss.backward()
            self.assertTrue(loss.isfinite())
            study.check_gradient(net)
            study.end_reader(ref)
        with self.assertRaises(ValueError):
            study.model("AF9")
        with self.assertRaises(ValueError):
            study.begin_reader(ref.train())
        with self.assertRaises(ValueError):
            trial.ResidualStudy("FG04")

    def test_deployed_graph_uses_only_the_observation(self):
        net=trial.CoupledG("JFH").eval()
        with torch.no_grad():
            net.path.joint.out.weight.normal_(std=.01)
            for n in (256,8192):
                y=torch.randn(2,n,dtype=torch.complex64)
                z=net(y)
                self.assertGreater((z-net(y,omit="joint")).abs().mean().item(),0)
                torch.testing.assert_close(z[:1],net(y[:1]),atol=2.e-5,rtol=1.e-4)
                graph=torch.jit.freeze(torch.jit.trace(net,y[:1],check_trace=False))
                torch.testing.assert_close(z[1:],graph(y[1:]),atol=2.e-5,rtol=1.e-4)
