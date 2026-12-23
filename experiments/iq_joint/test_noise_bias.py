import unittest
import torch
from torch import nn
import noise_bias as q


class NoiseTargets(unittest.TestCase):
    def test_opposite_and_clean_controls(self):
        z = torch.randn(52,256,dtype=torch.complex64)
        v = q.other_draw(z)
        torch.testing.assert_close(v[:24],z[24:48])
        torch.testing.assert_close(v[-4:],z[-4:])
        torch.testing.assert_close(q.other_draw(v),z)
        a,b = q.references(z,z)
        self.assertLess(float(b.abs().max()),1.e-4)
        self.assertGreater(float(a[:24].abs().max()),.05)
        self.assertLess(float(a[-4:].abs().max()),1.e-4)
        with self.assertRaises(ValueError):
            q.other_draw(z[:-1])

    def test_two_scales_are_packet_local(self):
        torch.manual_seed(710)
        for n in (256,8192):
            items = [torch.randn(3,n,dtype=torch.complex64) for _ in range(5)]
            net = q.Recovery("NBD1",nn.Identity(),n)
            nn.init.normal_(net.field.output[-1].weight)
            out = net.estimates(items)
            one = net.estimates([x[:1] for x in items])
            for mode in q.CONFIG.values():
                torch.testing.assert_close(out[mode][:1],one[mode],rtol=1.e-4,atol=1.e-4)
                self.assertTrue((q.rms(out[mode]-items[-1])<=.1201*q.rms(items[-1])).all())
            with self.assertRaises(ValueError):
                net(items[0].real)

    def test_both_fields_receive_gradients(self):
        data = [torch.randn(52,256,dtype=torch.complex64) for _ in range(5)]
        net = q.Recovery("NBD1",nn.Identity(),256)
        s = torch.randn_like(data[0])
        reader = lambda t:t.real[:,:6]
        loss,_ = q.objective(net,data,s,reader(s),reader)
        loss.backward()
        w = net.field.output[-1].weight
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertTrue(all(p.norm()>0 for p in w.grad.chunk(2)))


if __name__=="__main__":
    unittest.main()
