import unittest
import torch
from identity_direction import run,norm,shaped,target_step,effects


class SourceDirection(unittest.TestCase):
    def test_no_target_stage(self):
        for args in (("score","lora"),("predict","wisig"),("smoke","target"),("clean","wisig")):
            with self.assertRaises(ValueError):
                run(*args)

    def test_energy_matched_per_observation(self):
        a,b=torch.randn(2,12,256,dtype=torch.complex64)
        a[0]=0
        result=shaped(a,b)
        self.assertEqual(int(result[0].count_nonzero()),0)
        torch.testing.assert_close(norm(result[1:]),norm(b[1:]))
        torch.testing.assert_close(result[8:9],shaped(a[8:9],b[8:9]))

    def test_damped_margin_only_moves_when_needed(self):
        z,jac,goal=torch.randn(3,4,256,dtype=torch.complex64)
        jac[0]=0
        delta=torch.tensor([1.,0.,.05,2.])
        change=target_step(z,jac,delta,goal)
        self.assertEqual(int(change[:2].count_nonzero()),0)
        linear=(jac.conj()*change).real.sum(1)
        self.assertTrue((linear[2:]>0).all() and (linear[2:]<=delta[2:]+1.e-5).all())

    def test_correction_accounting(self):
        base=torch.tensor([[1.,0.],[0.,1.],[0.,1.],[1.,0.]])
        out=base.clone()
        out[:2]=out[:2].flip(1)
        v=torch.ones(4,8,dtype=torch.complex64)
        a=effects(out,base,torch.zeros(4,dtype=torch.long),v,v,v)
        self.assertEqual(a[:,:4].sum(0).tolist(),[2.,2.,1.,1.])
        torch.testing.assert_close(a[:,5],torch.ones(4))
