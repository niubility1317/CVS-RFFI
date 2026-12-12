from pathlib import Path
import tempfile
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_phase_cycle as p


class PhaseCycleTest(TestCase):
    def setUp(self):
        torch.manual_seed(2193)

    def test_equivariant_map_has_no_harmonic_response(self):
        base=torch.randn(6,2,2,256,dtype=torch.complex64)
        orbit=base[:,None].expand(-1,4,-1,-1,-1)
        self.assertTrue(torch.equal(p.harmonics(orbit),torch.zeros(6,2,2,3,256,dtype=base.dtype)))
        gram=p.accumulate(orbit,base[:,:,1],base[:,0,1])
        self.assertEqual(p.solve(gram).abs().max(),0.)
        with self.assertRaisesRegex(ValueError,"Timing"):
            p.FixedLag(torch.zeros(2)).predict(base)

    def test_mean_and_own_arm_independence(self):
        for n in (256,8192):
            orbit=torch.randn(3,4,2,2,n,dtype=torch.complex64)
            h=p.harmonics(orbit)
            torch.testing.assert_close(h[:,:,:,0]+h[:,:,:,1],orbit.mean(1)-orbit[:,0])
            starts=orbit[:,0,:,1]+torch.randn(3,2,n,dtype=orbit.dtype)*.003
            clean=torch.randn(3,n,dtype=orbit.dtype)
            w=p.solve(p.accumulate(orbit,starts,clean))
            estimates,individual=p.proposals(orbit,w,starts)
            changed=orbit.clone()
            changed[:,:,1]*=1j
            other,changed_standalone=p.proposals(changed,w,starts)
            torch.testing.assert_close(estimates[:,0,0],other[:,0,0])
            torch.testing.assert_close(individual[:,0],changed_standalone[:,0])
            idx=torch.tensor([0,1,0])
            ref=p.u.at(orbit[:,0,:,1],idx)
            axis=p.window(p.u.at(starts,idx)-ref)
            variants,part=p.combine(ref,axis,p.u.at(estimates,idx),idx)
            for label in ("cycle","only_d","only_g","direct","reverse","own","peer"):
                torch.testing.assert_close(p.rms(p.window(variants[label]-ref)),p.rms(axis),atol=4e-7,rtol=1e-5)
            torch.testing.assert_close(variants["cycle"],variants["natural_g"]+part[:,0].flatten(1))

    def test_supervised_intercept_reverses_on_exchanging_branches(self):
        x=torch.randn(3840,5)
        hit=torch.rand(3840,2,7)>.3
        y=hit.float()+torch.rand_like(hit.float())*.01
        index=(torch.arange(960)%4).repeat(4)
        def fit(features,h,merit,g):
            return p.center_gate((features,None,None,g,h,merit,None,None))
        left=fit(x,hit,y,index)
        right=fit(-x,hit.flip(1),y.flip(1),index)
        torch.testing.assert_close(p.r.estimate(left,x,False),-p.r.estimate(right,-x,False))
        index[-1]=0
        with self.assertRaisesRegex(ValueError,"groups"):
            fit(x,hit,y,index)

    def test_cycle_comparison_keeps_original_timing(self):
        waves=torch.ones(3,len(p.NAMES),dtype=torch.bool)
        waves[2,p.NAMES.index("pair_g")]=False
        control=torch.ones(3,7,dtype=torch.bool)
        control[:,1]=False
        idx=torch.zeros(3,dtype=torch.long)
        used=torch.ones(3,dtype=torch.bool)
        amount=torch.zeros(3,2)
        geo=torch.zeros(3,10,3)
        movements=torch.tensor([[.5,1.],[1.,.5],[.25,1.]])
        result=p.summary([(control,waves,idx,used,used,amount,geo,idx,movements)],"lora")
        self.assertEqual(result["cycle_movement"],[1.75,2.5])
        self.assertEqual(result["means"][1]["delta"],1)
        self.assertEqual(result["variants"]["plain_g"]["native"]["delta"],3)

    def test_no_foreign_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"runs"/p.CROSS_RUN
            (root/"lora").mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(p.CROSS_CODE)
            torch.save(dict(side="wisig",train=1800,seed=p.c.SEED,parent=p.PARENT,steps=p.c.STEPS),root/"lora"/"fields.pt")
            with self.assertRaisesRegex(ValueError,"source"):
                p.load_fields(Path(tmp),"lora")
