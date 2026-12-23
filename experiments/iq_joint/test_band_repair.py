import unittest
import torch
import band_repair as q


class BandRepairTest(unittest.TestCase):
    def test_phase_scale_and_singleton(self):
        for n in (256,8192):
            torch.manual_seed(31)
            y = torch.randn(3,n,dtype=torch.complex64)
            net = q.Subband(q.KEYS[7],torch.nn.Identity(),n)
            net.coeff.normal_()
            z = net(y)
            torch.testing.assert_close(z[:1],net(y[:1]))
            torch.testing.assert_close(net(y*2j),z*2j)
            self.assertTrue((q.rms(z-y) <= .03001*q.rms(y)).all())
            with self.assertRaises(ValueError):
                net(y.real)
            with self.assertRaises(ValueError):
                net(y[:,:-1])

    def test_complex_projection_and_pairs(self):
        torch.manual_seed(21)
        dataset = torch.randn(30,256,dtype=torch.complex64)
        t = torch.fft.fft(dataset)
        t[:,:16] *= 1+.15j
        z = torch.fft.ifft(t)
        m = q.Moments("cpu")
        with self.assertRaises(ValueError):
            m.solve(q.PLANS[0])
        m.add(z,z,dataset,False)
        with self.assertRaises(ValueError):
            m.solve(q.PLANS[7])
        with self.assertRaises(ValueError):
            m.add(z[:3],z[:3],dataset[:3],True)
        m.add(torch.cat((z,z)),torch.cat((z,z)),torch.cat((dataset,dataset)),True)
        self.assertEqual(float(m.gram[1].abs().max()),0.)
        net = q.Subband(q.KEYS[6],torch.nn.Identity(),256)
        net.coeff.copy_(m.solve(q.PLANS[6]))
        self.assertLess(q.rms(net(z)-dataset).mean(),.5*q.rms(z-dataset).mean())
        with self.assertRaises(ValueError):
            q.grouped({net.key:net,q.KEYS[8]:q.Subband(q.KEYS[8],net.backbone,256)},z)


if __name__=="__main__":
    unittest.main()
