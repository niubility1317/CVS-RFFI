import tempfile
from pathlib import Path
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_tangent_residual as z


class TangentTest(TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_angular_label_equals_true_fixed_energy_gain(self):
        for length in (256,8192):
            clean,ref,step,hint=torch.randn(4,5,length,dtype=torch.complex64)
            step*=.003
            states=torch.randn(5,5,length,dtype=torch.complex64)
            for i in (0,1):
                feat,v,g=z.coefficients(states,ref,step,hint,i)
                direction=z.norm(z.window(step))
                torch.testing.assert_close(z.dot(v,direction[:,:,None]),torch.zeros_like(g[...,0]),atol=2e-5,rtol=1e-5)
                obs=z.observations(states,ref,step,hint,i,clean)
                proj=obs[...,-10:-2]
                base=obs[...,-2]
                c=torch.randn_like(proj)*.15
                predicted=(base+2*(proj*c).sum(-1))/(1+4*((c.unsqueeze(-2)@g).squeeze(-2)*c).sum(-1)).sqrt()-base
                e=z.window(clean)*z.weak.local_reference(clean,ref)-z.window(ref)
                scale=(z.rms(e-z.window(step)).square()+(.01*z.rms(ref)[:,None]).square()).sqrt()
                move=(c[...,None]*v).sum(2)
                new=z.rotate(z.window(step),move,torch.zeros_like(move),2.)[0]
                actual=z.dot(z.norm(new)-direction,e)/scale
                torch.testing.assert_close(predicted,actual,atol=2e-5,rtol=1e-4)

    def test_reference_exchange_and_withdrawal(self):
        ref=torch.randn(4,256,dtype=torch.complex64)
        idx=torch.tensor((0,1,1,0))
        updates=torch.randn(4,2,2,8,32,dtype=torch.complex64)*.1
        axis=z.window(.003*ref)
        waves,missing,_=z.join(axis,updates,idx,ref)
        reversed_order,flags,_=z.join(axis,updates.flip(1),1-idx,ref)
        torch.testing.assert_close(waves[:,:8],reversed_order[:,:8])
        torch.testing.assert_close(waves[:,[8,9,10,11]],reversed_order[:,[9,8,11,10]])
        self.assertFalse((missing|flags).any())
        torch.testing.assert_close(waves[:,1],waves[:,8]+waves[:,9]-ref)
        for j in (0,1,2,3,4,6,7,10,11):
            torch.testing.assert_close(z.rms(z.window(waves[:,j]-ref)),z.rms(axis),atol=1e-6,rtol=1e-5)

    def test_zero_increment_and_missing_axis_are_not_amplified(self):
        ref=torch.randn(5,256,dtype=torch.complex64)
        idx=torch.tensor([1,0,0,1,0])
        zeros=torch.zeros(5,2,2,8,32,dtype=torch.complex64)
        axis=z.window(.003*ref)
        axis[0]=0.
        waves,no_peer,energy=z.join(axis,zeros,idx,ref)
        self.assertTrue(no_peer[1:].all())
        self.assertFalse(no_peer[0])
        self.assertLess(float(energy.max()),1e-7)
        torch.testing.assert_close(waves[0],ref[0].expand_as(waves[0]))
        torch.testing.assert_close(waves[:,1],ref+axis.flatten(1))

    def test_wrong_source_side_rejected_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'runs'/z.PARENT
            (folder/'lora').mkdir(parents=True)
            (folder/'CODE_COMMIT').write_text(z.COMMIT)
            torch.save(dict(side='wisig',seed=z.old.SEED,parent=z.old.FIT_PARENT),folder/'lora/risk.pt')
            with self.assertRaisesRegex(ValueError,"same-side"):
                z.frozen_risk(Path(tmp),'lora')
