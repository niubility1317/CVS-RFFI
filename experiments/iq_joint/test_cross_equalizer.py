import unittest
import numpy as np
import torch
import cross_equalizer as q
from cross_equalizer_run import paired_rows
from iq_inverse import delay


class CrossEqualizerTests(unittest.TestCase):
    def test_paired_u_only(self):
        groups = np.repeat(np.arange(5),1200)
        mates = np.arange(len(groups))^1
        levels = (np.arange(len(groups))//2)%3
        rows = paired_rows(groups,mates,levels,10)
        self.assertEqual(np.unique(rows).size,4800)
        self.assertGreaterEqual(rows.min(),10)
        np.testing.assert_array_equal(rows[:,1],mates[rows[:,0]])
        with self.assertRaises(ValueError):
            paired_rows(groups,mates,(np.arange(len(groups))%2),10)
        with self.assertRaises(ValueError):
            q.switch_pairs(torch.arange(13))

    def test_linear_convolution_and_timing(self):
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            taps = torch.randn(3,17,dtype=x.dtype)
            actual = q.apply_filter(x,taps)
            expected = sum(taps[:,j:j+1]*delay(x,j-4) for j in range(17))
            torch.testing.assert_close(actual,expected,atol=1.e-5,rtol=1.e-4)
            self.assertEqual(q.advance(x).shape,x.shape)
            torch.testing.assert_close(q.advance(x)[:,:-24],x[:,24:])

    def test_objectives_and_single_packet(self):
        torch.manual_seed(81)
        for n in (256,8192):
            y = torch.randn(6,n,dtype=torch.complex64)
            s = y+.1*torch.randn_like(y)
            x = torch.randn_like(y)
            kind = torch.tensor([1,2,0]*2)
            s[kind==0] = x[kind==0] = y[kind==0]
            def read(z):
                return z.real[:,:6],torch.view_as_real(z[:,:16])
            for k in q.KEYS:
                net = q.Recovery(k,n)
                loss,t = q.objective(net,y,s,x,kind,read if net.guided else None,1.)
                loss.backward()
                self.assertTrue(t.isfinite().all())
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                torch.testing.assert_close(net(y)[:1],net(y[:1]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                net(y.real)


if __name__=="__main__":
    unittest.main()
