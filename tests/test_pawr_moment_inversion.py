from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_moment_inversion as m


class MomentInverseTest(TestCase):
    def setUp(self):
        torch.manual_seed(2183)

    def test_derivative_matches_normalized_differences(self):
        for width in (32,128):
            a=torch.randn(3,2,width,dtype=torch.complex128)
            x=m.norm(a)
            jac=m.projected_gradients(x)
            for b,idx in ((0,[0,1,2,3,4,5]),(1,[0,1,2,3,6,7])):
                direction=torch.randn_like(x.real)*x*(1j if b==0 else 1.)
                def read(t):
                    return m.statistics(m.norm(x+t*direction))[...,idx]
                real=(read(1e-5)-read(-1e-5))/2e-5
                torch.testing.assert_close(m.dot(jac[:,:,b,:6],direction[:,:,None]),real,atol=1e-8,rtol=1e-5)

    def test_disjoint_moments_at_same_reference(self):
        for n in (256,8192):
            v=torch.randn(2,5,n,dtype=torch.complex64)
            x=v[:,2].clone()
            first=m.sample(v,x,x)
            self.assertLess(first[2].abs().max(),2e-6)
            for arm,factor in ((0,torch.exp(1j*torch.randn_like(x.real)*.4)),
                               (1,.8+torch.rand_like(x.real)*.4)):
                _,_,target,linear,_=m.sample(v,x,x*factor)
                for val in (target,linear):
                    self.assertLess(val[:,:,1-arm,:6].abs().max(),2e-6)
                    self.assertGreater(val[:,:,arm,:6].abs().max(),.001)
                test=v.clone()
                test[:,(3-2*arm):(5-2*arm)]*=1.6j
                torch.testing.assert_close(m.describe(test,x)[-1][arm],first[arm])

    def test_no_direction_leakage_and_zero_dose(self):
        x=m.norm(torch.randn(5,8,32,dtype=torch.complex64))
        axis=torch.randn_like(x)*.003
        axis[1]=0.
        d,g=m.projected_gradients(x).unbind(2)
        def trial(b):
            return (b*torch.randn_like(b.real[...,0,None])).sum(2)
        dy,gain=trial(d),trial(g)
        self.assertLess((dy*gain.conj()).real.abs().max(),3e-5)
        proposals=torch.stack((dy,gain),1)[:,None].expand(-1,6,-1,-1,-1)
        steps,parts=m.alternatives(axis,proposals)
        torch.testing.assert_close(steps[0],steps[14]+steps[15])
        torch.testing.assert_close(steps[0],parts.sum(1))
        self.assertEqual(torch.stack(steps)[:,1].abs().max(),0.)
        for i in (0,2,3,6,7,8,9,10,11,12,13,16,17):
            torch.testing.assert_close(m.rms(steps[i]),m.rms(axis),atol=5e-7,rtol=1e-5)
        empty,_=m.direct_step(axis,torch.zeros_like(proposals[:,0]))
        torch.testing.assert_close(empty,axis)

    def test_split_rejects_foreign_domain(self):
        with self.assertRaises(ValueError):
            m.weak.roles(None,"mixed")
