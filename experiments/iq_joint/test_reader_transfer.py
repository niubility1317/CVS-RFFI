import unittest
import torch
from torch import nn
import reader_transfer as q
import reader_transfer_run as run


class ReaderTransferTests(unittest.TestCase):
    def test_scope_of_two_fits(self):
        for s in run.b.SIDES:
            a,b = (run.signature(s,k) for k in ("RXT0","RXT3"))
            self.assertEqual(b["guidance"][:1],a["guidance"])
            self.assertEqual(set(b["guidance"]),set(run.SEEDS[:2]))
            self.assertNotIn(b["diagnostic"],b["guidance"])
            self.assertEqual(b["evaluation"],2026092702 if s=="lora" else 2026092701)
        with self.assertRaises(ValueError):
            run.signature("lora","BTL1")

    def test_held_receiver_is_really_omitted(self):
        torch.manual_seed(4)
        x = torch.randn(3900,q.COUNT+2)
        x[:,-1] = 1
        labels = torch.arange(5).repeat_interleave(60)
        old = q.solve(q.moments(x,labels),3900)
        x[[366,2166,3661],-2] = 500.
        new = q.solve(q.moments(x,labels),3900)
        torch.testing.assert_close(old[1],new[1],rtol=0,atol=0)
        self.assertGreater((new[2]-old[2]).abs().max(),.1)
        with self.assertRaises(ValueError):
            q.moments(x,labels*0)

    def test_physical_derivative_and_packet_independence(self):
        torch.manual_seed(140)
        for n in (256,8192):
            y = torch.randn(4,n,dtype=torch.complex64)
            z = y+.1*torch.randn_like(y)
            data = q.describe(y,z)
            def reader(v):
                return v.real[:,:2]
            goal = torch.tensor([[10.,-3.]]).expand(4,-1)
            measured = q.slope(data,goal,reader,False)
            c = torch.randn(q.TERMS*2,q.FEATURES)*.01
            step = q.edits(data,c[None].repeat(5,1,1))
            def margin(scale):
                a,b = reader(q.render(z,scale*step[:,0])).unbind(1)
                return a-b
            torch.testing.assert_close(measured[:,:-2]@c.flatten(),(margin(.01)-margin(-.01))/.02,
                                       atol=.00004,rtol=.001)
            torch.testing.assert_close(q.combine(step,True),step[:,0],atol=.000002,rtol=.001)
            net = q.Recovery("RXT3",nn.Identity(),n)
            net.coeff.normal_(std=3.)
            wave = net(y)
            self.assertTrue((q.rms(wave-y)<=.05001*q.rms(y)).all())
            torch.testing.assert_close(net(y[:1]),wave[:1],atol=.0001,rtol=.0001)
            with self.assertRaises(ValueError):
                net(y.real)
            switched = torch.randn_like(step)
            self.assertTrue((q.rms(q.combine(switched,True))<=q.rms(q.combine(switched,False))+1.e-7).all())


if __name__=="__main__":
    unittest.main()
