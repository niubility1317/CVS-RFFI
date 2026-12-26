import unittest
import torch
from torch import nn
import midpoint_edit as q


class Tests(unittest.TestCase):
    def test_pair_and_holdout(self):
        torch.set_num_threads(2)
        train = torch.arange(300).reshape(60,5)[:,:4].flatten()
        keys = q.indices(train)
        self.assertEqual(len(keys),1440)
        rows = keys[torch.arange(11,-1,-1)]
        ix = torch.cat((rows,rows+1800,torch.tensor([3600,3601])))
        y = torch.randn(3900,256,dtype=torch.complex64)
        net = nn.Linear(256,256,bias=False,dtype=torch.complex64)
        with torch.no_grad():
            net.weight.copy_(torch.eye(256))
        mid = q.midpoint(net,y,keys)
        recovered = q.take((keys,mid),ix)
        torch.testing.assert_close(recovered,.5*(y[rows]+y[rows+1800]))
        ix[0],ix[12] = 24,1824
        with self.assertRaises(ValueError):
            q.take((keys,mid),ix)
        with self.assertRaises(ValueError):
            q.indices(torch.arange(300))
        with self.assertRaises(ValueError):
            q.midpoint(net,y,torch.tensor([1800]))

    def test_target_and_deployed_model(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        for n in (256,8192):
            x = torch.randn(26,n,dtype=torch.complex64)
            y = x+.2*torch.randn_like(x)
            mid = (y[:12]+y[12:24])*.5
            reader = lambda t:t[:,:6].real
            for k in q.KEYS:
                m = q.Recovery(k,nn.Identity(),n)
                teacher = q.teacher(k,mid,y)
                self.assertTrue(torch.equal(teacher[-2:],y[-2:]))
                self.assertTrue(torch.equal(teacher[:12],teacher[12:24]))
                alt = q.teacher(k,mid,torch.cat((y[12:24],y[:12],y[24:])))
                torch.testing.assert_close(alt,teacher)
                z = m(y)
                torch.testing.assert_close(z,y)
                loss,_ = q.objective(k,z,teacher,y,reader(x),reader(y),
                                     reader if k in q.KEYS[2:] else None,y,12)
                loss.backward()
                self.assertGreater(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True),0)
            with torch.no_grad():
                m.frames[0].readout[-1].bias.fill_(.2)
                z = m(y[:2])
                torch.testing.assert_close(z,torch.cat([m(t[None]) for t in y[:2]]),rtol=.001,atol=.001)
                self.assertLessEqual((q.rms(z-y[:2])/q.rms(y[:2])).max(),.08001)
            with self.assertRaises(ValueError):
                m(y.real)
            with self.assertRaises(ValueError):
                m(y[:,:-1])
        with self.assertRaises(ValueError):
            q.Recovery("SFP2",nn.Identity(),256)


if __name__=="__main__":
    unittest.main()
