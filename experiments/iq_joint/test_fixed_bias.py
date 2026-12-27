import unittest
import torch
from torch import nn
import fixed_bias_run as run
from fixed_bias_run import q


class Op(nn.Module):
    def forward(self,y):
        return y/(1.+.07*y.abs())


class Tests(unittest.TestCase):
    def test_native_and_signs(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            nets = {k:q.Recovery(k,Op(),n) for k in q.KEYS}
            z = Op()(y)
            for net in nets.values():
                net.table[:,0,3] = .2
                net.table[:,1,0] = .3
                net.table[:,1,1] = .22
            v = q.grouped(nets,y)
            torch.testing.assert_close(v["FPR0"]+v["FPR1"],2*z)
            torch.testing.assert_close(v["FPR2"],v["FPR0"])
            torch.testing.assert_close(v["FPR3"],z)
            self.assertLessEqual(float((q.rms(v["FPR0"]-z)/q.rms(z)).max()),.02001)
            for k,m in nets.items():
                torch.testing.assert_close(v[k],torch.cat([m(t[None]) for t in y]))
                with self.assertRaises(ValueError):
                    m(y.real)
                with self.assertRaises(ValueError):
                    m(y[:,:-1])

    def test_independent_receiver(self):
        cell = torch.zeros(35,dtype=torch.long)
        view = torch.arange(7).repeat(5)
        rx = torch.arange(5).repeat_interleave(7)
        events = torch.zeros(35,2,4)
        events[rx==0,1,0] = 1.
        rows = run.crossfit(cell,events,rx,view)
        selected = [r for r in rows if r['key']=='FPR3' and r['view']=='six']
        self.assertEqual([r['positive'] for r in selected],[0,6,6,6,6])
        self.assertEqual(selected[0]['expected_gain'],0.)
        with self.assertRaises(ValueError):
            run.estimate(cell,events[:-1])
        with self.assertRaises(ValueError):
            run.crossfit(cell,events,rx,view*0)
