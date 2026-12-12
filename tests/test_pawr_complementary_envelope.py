import unittest

import torch

from experiments.pamf_lora_main import pawr_split_complementary_envelope as c


class ComplementaryEnvelopeTest(unittest.TestCase):
    def test_swap_and_energy_on_both_lengths(self):
        gen=torch.Generator().manual_seed(83)
        for width in (256,8192):
            x=torch.randn(6,3,4,width,generator=gen,dtype=torch.complex64)
            idx=torch.tensor([0,0,1,1,0,1])
            enabled=torch.tensor([1,0,1,1,1,0],dtype=torch.bool)
            y,parts,own,accepted,_=c.candidates(x,idx,enabled)
            swapped,back,other,second,_=c.candidates(x[:,(1,0,2)],1-idx,enabled)
            self.assertTrue(torch.equal(enabled,accepted))
            self.assertTrue(torch.equal(accepted,second))
            torch.testing.assert_close(swapped,y)
            torch.testing.assert_close(back.flip(1),parts)
            torch.testing.assert_close(other.flip(1),own)
            ref=c.u.at(x[:,:2,0],idx)
            actual=c.rms(y)/c.rms(ref)[:,None]
            target=enabled[:,None]*torch.tensor([.012,.012,.012,.012,.003])
            torch.testing.assert_close(actual,target,atol=1e-7,rtol=1e-5)
            prod=(y+ref[:,None])*ref[:,None].conj()
            self.assertLess(prod.imag.abs().max().item(),3e-6)
            self.assertTrue((prod.real>=0).all())
            torch.testing.assert_close(c.u.at(own,idx),y[:,0],atol=1e-6,rtol=1e-5)

    def test_duplicate_direction_and_orthogonal_donor(self):
        d=torch.tensor([[1.,1.,-1.,-1.]],dtype=torch.complex64)
        g=torch.tensor([[1.,-1.,1.,-1.]],dtype=torch.complex64)
        choice=torch.tensor([0])
        for other,expected in ((d,d),(g,(d+.35*g)/(1+.35**2)**.5)):
            parts,_=c.orthogonal(torch.stack((d,other),1),choice,c.RATIO)
            torch.testing.assert_close(parts.sum(1),expected)
