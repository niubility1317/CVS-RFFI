import unittest
import torch
import detail_residual as m
import detail_residual_run as r
from predict import modes


class DetailTests(unittest.TestCase):
    def test_zero_start_bounded_and_independent(self):
        net=m.Editor()
        y,a,b=torch.randn(3,4,256,dtype=torch.complex64)
        self.assertEqual(float(net(y,a,b)[0].abs().max()),0.)
        torch.nn.init.normal_(net.mix.weight,std=2.)
        delta,_=net(y,a,b)
        torch.testing.assert_close(delta[:1],net(y[:1],a[:1],b[:1])[0])
        self.assertLessEqual(float((m.rms(delta)/m.rms(a)).max()),.020001)

    def test_preservation(self):
        label=torch.zeros(4,dtype=torch.long)
        a=torch.tensor([[0.,1.],[0.,1.],[1.,0.],[1.,0.]])
        b=a[[0,2,1,3]]
        self.assertEqual(r.strata(label,a,b).tolist(),list(range(4)))

    def test_corrupt_twins(self):
        info=torch.tensor([[i,0,k,2] for i in range(150)
                           for k in [*range(9),*range(18,27),36]])
        pairs=r.twins(info)
        for idx,paired in r.batches(pairs,torch.Generator().manual_seed(91)):
            if paired:
                self.assertTrue(torch.equal(info[idx[:25],0],info[idx[25:],0]))
                self.assertTrue(torch.equal(info[idx[:25],2]+18,info[idx[25:],2]))
        info[9,3]=5
        with self.assertRaises(ValueError):
            r.twins(info)

    def test_registration(self):
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for s in ("lora","wisig"):
                v=r.metadata(s,key)
                self.assertFalse(v["target_reads"] or v["U_label_reads"] or v["f_updated"])
                self.assertEqual(v["updates"],2280 if key==m.first(key) else 0)
                self.assertTrue(all('/'+s+'/' in path for path in v['sources']))
        for args in [('train','wisig','LDR1'),('predict','both','LDR0'),('score','lora','LDR0')]:
            with self.assertRaises(ValueError):
                r.run(*args)
