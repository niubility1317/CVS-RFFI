import unittest
import torch
from torch import nn
import flow_edit as q


class Tests(unittest.TestCase):
    def test_grid_and_teacher(self):
        torch.manual_seed(14)
        torch.set_num_threads(2)
        for steps in (1,4):
            t = q.times(steps,"cpu")
            self.assertEqual(t.shape,(26,1))
            self.assertTrue(torch.equal(t[:12],t[12:24]))
            self.assertTrue(torch.equal(t*steps,(t*steps).floor()))
            self.assertTrue(((t>=0)&(t<1)).all())
        with self.assertRaises(ValueError):
            q.times(0,"cpu")
        for n in (256,8192):
            x = torch.randn(14,n,dtype=torch.complex64)
            x = torch.cat((x[:12],x))
            y = x+.2*torch.randn_like(x)
            read = lambda v: v.real[:,:6]
            for i,k in enumerate(q.KEYS):
                model = q.Recovery(k,nn.Identity(),n)
                self.assertEqual(model.steps,1 if i%2==0 else 4)
                self.assertTrue(torch.equal(model(y[:2]),y[:2]))
                loss,parts = q.training(model,y,y,x,read(x),read(y),read if i>=2 else None)
                self.assertEqual(len(parts),7)
                loss.backward()
                self.assertGreater(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True),0)
                with self.assertRaises(ValueError):
                    q.training(model,y[:24],y,x,read(x),read(y),read)
            with torch.no_grad():
                model.frames.net[-1].weight.normal_(0.,.15)
                result = model(y[:3])
                self.assertGreater((result-y[:3]).abs().mean(),.001)
                self.assertLessEqual((q.rms(result-y[:3])/q.rms(y[:3])).max(),.08001)
                torch.testing.assert_close(result,torch.cat([model(t[None]) for t in y[:3]]),rtol=.001,atol=.001)
                torch.testing.assert_close(model(1j*y[:3]),1j*result,rtol=.001,atol=.001)
                with self.assertRaises(ValueError):
                    model(y.real)
                with self.assertRaises(ValueError):
                    model(y[:,:-1])
        with self.assertRaises(ValueError):
            q.Recovery("JSP3",nn.Identity(),256)

    def test_rollout_schedule(self):
        class Field(nn.Module):
            def forward(self,y,state,t):
                observed.append(t[0,0].item())
                return torch.zeros_like(y)
        for k in q.KEYS:
            net = q.Recovery(k,nn.Identity(),256)
            observed = []
            net.frames = Field()
            net(torch.randn(2,256,dtype=torch.complex64))
            self.assertEqual(observed,[0.,.25,.5,.75] if k in ("FLV1","FLV3") else [0.])


if __name__=="__main__":
    unittest.main()
