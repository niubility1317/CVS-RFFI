import unittest
import torch
from torch import nn
import covariance_iq as q
import covariance_iq_run as r


class Tests(unittest.TestCase):
    def test_every_complex_product_matches_single_packet(self):
        torch.set_num_threads(2)
        torch.manual_seed(173)
        net=q.Recovery("WNR1",nn.Identity(),256)
        net.weight.normal_()
        net.basis[:64]=torch.eye(64,dtype=torch.complex64)
        z=torch.randn(12,256,dtype=torch.complex64)
        h=torch.randn(12,64,dtype=torch.complex64)
        parts=(z,torch.ones_like(z),h,torch.arange(12)%4)
        ref=torch.cat([net.synthesize(tuple(p[i:i+1] for p in parts)) for i in range(12)])
        for n in (2,12):
            batch=tuple(p[:n].contiguous() for p in parts)
            for _ in range(32):
                torch.testing.assert_close(net.synthesize(batch),ref[:n],rtol=1.e-5,atol=1.e-6)

    def test_repeat_covariance(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        x=torch.randn(30,64,dtype=torch.complex64)
        ref=x.repeat(2,1)
        h=(x+.1).repeat(2,1)
        ids=torch.arange(60)%4
        n,c=q.noise_moments(h,ref,ids)
        self.assertEqual(int(n.sum()),60)
        self.assertGreater(c[:,0].abs().max().item(),0.)
        self.assertEqual(c[:,1].abs().max().item(),0.)
        z=q.solve(torch.eye(64),n,c,"WNR3")
        self.assertEqual(float(z.abs().max()),0.)
        with self.assertRaises(ValueError):
            q.noise_moments(h[:-1],ref[:-1],ids[:-1])
        with self.assertRaises(ValueError):
            r.signature("wisig","SFP3")

    def test_geometry_and_single_packet(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            x=torch.randn(96,n,dtype=torch.complex64)
            t,mu,basis,signal=q.signal_basis(x)
            torch.testing.assert_close(basis.mH @ basis,torch.eye(64,dtype=x.dtype),atol=2e-5,rtol=1e-4)
            net=q.Recovery("WNR3",nn.Identity(),n)
            net.pilot.copy_(t)
            net.mu.copy_(mu)
            net.basis.copy_(basis)
            net.weight.copy_(torch.view_as_real(q.solve(signal,torch.ones(4),signal.repeat(4,2,1,1),"WNR3")))
            z=net(x[:2])
            torch.testing.assert_close(z[:1],net(x[:1]),atol=.001,rtol=.001)
            self.assertTrue((q.rms(z-x[:2])/q.rms(x[:2])<=.02001).all())
            self.assertEqual(r.size(net)["parameters"],32768)
            with self.assertRaises(ValueError):
                net(x.real)
            with self.assertRaises(ValueError):
                net(x[:,:-1])
        self.assertEqual(len(r.tasks()),14)
        for name,stage,args,deps,outputs in r.tasks():
            if stage=="score":
                self.assertEqual(deps,[args[1]+"-predict-G0"])


if __name__=="__main__":
    unittest.main()
