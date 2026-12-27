import unittest
import torch
import multi_guide as q
from test_peer_cycle import Fake


class Tests(unittest.TestCase):
    def test_common_descent(self):
        torch.set_num_threads(2)
        g = torch.randn(10,32,dtype=torch.complex64)
        h = torch.randn_like(g)
        h[0] = -g[0]
        h[1] = g[1]
        v,w = q.mix(g,h,True)
        self.assertTrue(((w>=0)&(w<=1)).all())
        for a in (g,h):
            self.assertTrue((((a-v)*v.conj()).real.sum(1)>=-1.e-4).all())
        torch.testing.assert_close(v[0],torch.zeros_like(v[0]))
        torch.testing.assert_close(v[1],g[1])
        torch.testing.assert_close(q.mix(g,h,False)[0],.5*(g+h))

    def test_actual_complex_derivative(self):
        torch.manual_seed(45)
        z = torch.randn(6,256,dtype=torch.complex64)
        clean = torch.randn_like(z)
        y = torch.randn_like(z,requires_grad=True)
        def make(w):
            return lambda u:(u.real@w,u.real+u.imag)
        refs = [make(torch.randn(256,6)*.07) for _ in range(2)]
        labels,anchor = refs[0](clean)[0],refs[0](z)[0]
        a = q.guide_term(y,z,clean,refs[0],(labels,anchor))[1]
        b = q.guide_term(y,z,clean,refs[1],None)[1]
        val,stats = q.guided(y,z,clean,labels,anchor,readers=refs,adaptive=True)
        torch.testing.assert_close(torch.autograd.grad(val,y)[0],q.mix(a,b,True)[0])
        self.assertTrue(stats.isfinite().all())
        for k in q.KEYS[:2]:
            net = q.Recovery(k,Fake(),256)
            loss,record = q.objective(net,q.parts(net.backbone,z),clean,labels,anchor,refs,1.)
            loss.backward()
            self.assertEqual(len(record)+1,len(q.FIELDS))
            self.assertGreater(torch.nn.utils.clip_grad_norm_(net.field.parameters(),1.,error_if_nonfinite=True),0)
            with self.assertRaises(ValueError):
                q.objective(net,q.parts(net.backbone,z),clean,labels,anchor,refs[:1],1.)
