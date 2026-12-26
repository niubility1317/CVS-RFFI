import unittest
from torch import nn
import torch
import mode_couple as q


class Tests(unittest.TestCase):
    def test_modal_phase(self):
        torch.set_num_threads(2)
        torch.manual_seed(25)
        u,r = [torch.randn(3,12,20,dtype=torch.complex64) for _ in range(2)]
        phase = torch.polar(torch.ones(3,12,1),torch.randn(3,12,1))
        for coupled in (False,True):
            x,y = q.channels(u,r,coupled)
            a,b = q.channels(u*phase,r*phase,coupled)
            torch.testing.assert_close(x,a)
            torch.testing.assert_close(y*phase[:,:,None],b)
        plain,d = q.channels(u,r,False)
        torch.testing.assert_close(plain,x)
        self.assertGreater((d-y).abs().mean(),.001)

    def test_transfer(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)
        for n in (256,8192):
            x = torch.randn(5,n,dtype=torch.complex64)
            y = x+.12*torch.randn_like(x)
            reader = lambda x:x[:,:6].real
            z = .7*x+.3*y
            for k in q.KEYS:
                net = q.Recovery(k,nn.Identity(),n)
                self.assertTrue(torch.equal(net(y),y))
                loss,s = q.objective(k,net.correct(y,z),x,z,reader(x),reader(z),reader,y,2)
                loss.backward()
                self.assertGreater(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True),0.)
                with torch.no_grad():
                    net.frames.net[-1].weight.normal_(0.,.2)
                    out = net(y)
                    self.assertLessEqual((q.rms(out-y)/q.rms(y)).max(),.08001)
                    torch.testing.assert_close(out,torch.cat([net(t[None]) for t in y]),rtol=.001,atol=.001)
                    torch.testing.assert_close(net(1j*y),1j*out,rtol=.001,atol=.001)
                with self.assertRaises(ValueError):
                    net(y[:,:-1])
                with self.assertRaises(ValueError):
                    net(y.real)
        with self.assertRaises(ValueError):
            q.Recovery("FSV2",nn.Identity(),256)


if __name__=="__main__":
    unittest.main()
