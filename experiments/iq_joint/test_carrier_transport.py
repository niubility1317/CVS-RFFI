import unittest
import torch
import carrier_transport as q


class Tests(unittest.TestCase):
    def test_covariance_match(self):
        torch.set_num_threads(2)
        for dtype in (torch.complex128,torch.float64):
            h = torch.randn(200,13,dtype=dtype)
            g = torch.randn(200,13,dtype=dtype)
            a,b = h.mH@h,g.mH@g
            t = q.transport(a,b)
            torch.testing.assert_close(t.mH@a@t,b)

    def test_improper_coordinates(self):
        torch.manual_seed(39)
        z = torch.randn(1024,q.RANK,dtype=torch.complex64)
        x = .1+z+.35*z.conj()
        level = torch.arange(len(z))%2
        fits,counts = q.solve(z,x,level)
        self.assertEqual(counts,[512,512,0,0])
        costs = []
        for k in q.KEYS[:2]:
            w = fits[k][level]
            pred = q.reals(z)+(q.reals(z)[:,:,None]*w[:,:-1]).sum(1)+w[:,-1]
            costs.append((pred-q.reals(x)).square().mean())
        self.assertLess(costs[1],costs[0]*.01)
        with self.assertRaises(ValueError):
            q.solve(z,x[:-1],level)
        for n in (256,8192):
            models = {k:q.Recovery(k,torch.nn.Identity(),n) for k in q.KEYS}
            b = torch.randn(n,q.RANK,dtype=torch.complex64)/n**.5
            y = torch.randn(3,n,dtype=torch.complex64)
            for k,m in models.items():
                m.weight.copy_(fits[k])
                m.pilot.copy_(y[:1])
                m.basis.copy_(b)
            for k,v in q.grouped(models,y).items():
                torch.testing.assert_close(v,torch.cat([models[k](t[None]) for t in y]),rtol=.001,atol=.001)
                self.assertLessEqual(((q.rms(v-y)/q.rms(y)).max()).item(),.02001)
                with self.assertRaises(ValueError):
                    models[k](y[:,:-1])
