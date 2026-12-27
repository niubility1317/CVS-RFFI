import unittest
import torch
import period_prior as q


class Tests(unittest.TestCase):
    def test_native_replay_and_blending(self):
        torch.manual_seed(38)
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            cal = q.Prior(n)
            m = {k:q.Recovery(k,torch.nn.Identity(),n,cal) for k in q.KEYS}
            batch = q.grouped(m,y)
            for i,k in enumerate(q.KEYS):
                loaded = q.Recovery(k,torch.nn.Identity(),n)
                loaded.load_state_dict(m[k].state_dict(),strict=True)
                with torch.no_grad():
                    z = torch.cat([loaded(a[None]) for a in y])
                torch.testing.assert_close(z,batch[k],atol=.0001,rtol=.0001)
                if i>=2:
                    torch.testing.assert_close(z,.5*(batch[q.KEYS[i-2]]+y),atol=.0001,rtol=.0001)
                with self.assertRaises(ValueError):
                    loaded(y[:,:-1])
                with self.assertRaises(ValueError):
                    loaded(y.real)
            with self.assertRaises(ValueError):
                cal.set_moment("cycle",torch.zeros(20,20))

    def test_right_covariance_and_coherent_gain(self):
        cal = q.Prior(256)
        t = torch.randn(180,20,dtype=torch.complex64)
        c = t.mH@t
        cal.set_moment("cycle",c)
        c = c/c.diagonal().real.mean()
        x = t[:4,None,:].expand(-1,12,-1).contiguous()
        v = torch.full((4,1),.25)
        plain,protected,_ = cal.apply_prior(x,v,"cycle",True)
        for f,z in ((1,plain),(12,protected)):
            w = torch.linalg.solve(c+torch.eye(20)/(3*f),c)
            torch.testing.assert_close(z,x@w,atol=1.e-5,rtol=1.e-5)
        with self.assertRaises(ValueError):
            q.Recovery("PVS3",torch.nn.Identity(),256)
