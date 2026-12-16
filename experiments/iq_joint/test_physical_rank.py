import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import bindings as b
import hard_replay
from physical_rank_run import ARMS, PhysicalN5, Study, config, physical_targets
from action_run import objective, SEED, STEPS
from many import Many
from observable_run import TwoVisits
from panel import SCREEN_ARMS
from predict import modes


class PhysicalRankTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)

    def test_control_draws_and_true_schedule(self):
        for side,n,nl,half in (("wisig",62700,6300,48),("lora",27700,2800,8)):
            idx=np.arange(n)^1
            levels=(np.arange(n)//2)%3
            sims=[hard_replay.Replay(idx,nl,side,SEED,None,key,levels=levels,extra=1)
                  for key in ("uniform","replay","fresh")]
            standard=TwoVisits(idx,nl,side,True,extra=1,seed=SEED)
            for step in range(STEPS[side]):
                a,before,clean=standard.plan(half)
                ordinary,old,new=[obj.choose(half) for obj in sims]
                if step<8:
                    np.testing.assert_array_equal(ordinary[0],np.repeat(a,2))
                    np.testing.assert_array_equal(ordinary[1],np.where(clean,-1,before*2+np.arange(2)).ravel())
                    for ids,code in (old,new):
                        np.testing.assert_array_equal(ids,ordinary[0])
                        np.testing.assert_array_equal(code<0,clean.ravel())
                        np.testing.assert_array_equal(code[:half],code[half:])
                    obs=old[1]>=0
                    np.testing.assert_array_equal(sims[1].scenes[old[0][obs],old[1][obs]],
                                                  sims[2].scenes[new[0][obs],new[1][obs]])
            shapes=[m.coverage() for m in sims]
            for m,c in zip(sims,shapes):
                m.validate_coverage(c)
            for k in ("L","U"):
                self.assertEqual(shapes[1][k]["scenes"],shapes[2][k]["scenes"])
                self.assertEqual(shapes[1][k]["new_inputs"],0)
                self.assertGreaterEqual(shapes[2][k]["min_low_suburban"],1)
                self.assertGreaterEqual(shapes[2][k]["min_low_urban"],1)
                self.assertGreaterEqual(shapes[2][k]["new_unique"],shapes[2][k]["packets"]*2)
                self.assertEqual(shapes[0][k]["clean"],shapes[2][k]["clean"])
                for key,val in standard.coverage()[k].items():
                    self.assertEqual(shapes[0][k][key],val)

    def test_mixed_packet_sources_match_trace(self):
        n=96
        sim=hard_replay.Replay(np.arange(n)^1,24,"wisig",SEED,None,"fresh",levels=np.arange(n)//2%3,extra=1)
        # Encode physical packet and observation number in every element.
        identify=np.arange(n)[:,None]*100+np.arange(18)
        data=np.broadcast_to(identify[:,:,None,None],(n,18,2,256)).astype(np.complex64)
        tags=np.broadcast_to(identify[:,:,None,None],(n,18,4,16)).astype(np.float32)
        bank=np.concatenate([np.ones((n,1,256),np.complex64),data[:,:2].reshape(n,4,256)],1)
        sim.extra=data[:,2:12].reshape(n,5,2,2,256)
        sim.trace=tags[:,:12].reshape(n,6,2,4,16)
        sim.fresh=data[:,12:]
        sim.fresh_trace=tags[:,12:]
        with patch.object(b,"tensor",side_effect=torch.from_numpy),patch.object(torch.Tensor,"cuda",lambda v:v):
            for _ in range(28):
                ids,x,y,s,offset,t=sim(bank,sim.mates,24,None,48,"wisig")
                np.testing.assert_array_equal(y[:,0].real,t[:,0,0])
                mask=offset.numpy().astype(bool)
                np.testing.assert_array_equal(y[:,0].real.numpy()[mask]//100,ids[mask])
                self.assertTrue((y[~mask]==x[~mask]).all())
            with self.assertRaises(ValueError):
                sim(bank,sim.mates,24,None,48,"lora")

    def test_gradient_and_identity_initialization(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(32,10)
            def forward(self,x):
                h=x[:,:16].flatten(1)
                return self.fc(h),h
        teacher=Reader().requires_grad_(False)
        base=Many("N5")
        nn.init.normal_(base.context.kernel.decode[-1].weight,std=.02)
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(5,256,dtype=torch.complex64)
        data=torch.view_as_real(x)
        cache=(data,*teacher(data))
        tr=torch.rand(8,4,16)
        tr[...,11:13]*=.1
        y=x[ids]+.2*torch.randn_like(x[ids])
        batch=ids,x[ids],y,x[ids],torch.zeros(8,dtype=torch.long),tr
        for arm in ARMS:
            self.assertIn(arm,SCREEN_ARMS)
            self.assertEqual(modes(arm),["raw","restored","tuned_raw","tuned_restored"])
            study=Study(arm)
            if arm.startswith("HR") and arm!="HR7":
                continue
            g=study.model("AF0")
            for part in ("base","context","repeat"):
                getattr(g,part).load_state_dict(getattr(base,part).state_dict(),strict=True)
            torch.testing.assert_close(base(y),g(y))
            self.assertCountEqual([id(p) for p in g.parameters() if p.requires_grad],
                                  [id(p) for group in g.optimizer_groups() for p in group["params"]])
            loss,_=objective(g,study.arm,teacher,torch.view_as_real,"lora",batch,cache,
                             Reader(),np.array([1,3]),2,alignment=study.alignment)
            loss.backward()
            self.assertTrue(loss.isfinite())
            self.assertGreater(g.path.up.weight.grad.norm(),0.)
            self.assertTrue(all(p.grad is None for p in g.context.parameters()))
            if study.method not in ("LR0","LR1"):
                study.check_gradient(g)
        with self.assertRaises(ValueError):
            config("LR8")

    def test_only_predicted_fields_reach_adapter(self):
        g=PhysicalN5("LR5").eval()
        nn.init.normal_(g.context.kernel.decode[-1].weight,std=.02)
        nn.init.normal_(g.path.up.weight,std=.05)
        with torch.no_grad():
            for n in (256,8192):
                y=torch.randn(2,n,dtype=torch.complex64)
                z=g(y)
                self.assertGreater((z-g.compute(y,"",False,lambda q:q+1)[0]).abs().max(),0.)
                torch.testing.assert_close(z[:1],g(y[:1]),rtol=2e-4,atol=3e-5)
                for mode in ("time","context","path","repeat","spectral","primary","secondary"):
                    self.assertTrue(g(y,omit=mode).isfinite().all())
        self.assertTrue(physical_targets(torch.zeros(1,4,16),8).isfinite().all())
