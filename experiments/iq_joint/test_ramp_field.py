import unittest
import torch
import ramp_field as q


class ReferenceTest(unittest.TestCase):
    def test_noninteger_turns_and_differentiability(self):
        for n in (256,8192):
            t = torch.arange(n)/n
            x = torch.polar(torch.ones(n),14*t).expand(3,n)
            angle = 2*torch.pi*t*torch.tensor([[-1.37],[0.0],[2.234]])+.92
            z = x*torch.polar(torch.ones_like(angle),angle)
            torch.testing.assert_close(q.match(z,x,z),x,atol=.001,rtol=.001)
            pred = (z+.02*torch.randn_like(z)).requires_grad_(True)
            loss = (q.match(pred,x,z)-x).abs().square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all() and pred.grad.norm()>0)
            with self.assertRaises(ValueError):
                q.reference_rotation(z,x[:1])

    def test_identical_deployment(self):
        net = q.Recovery("RPA7",torch.nn.Identity(),256)
        old = q.base.Recovery("CGR7",torch.nn.Identity(),256)
        torch.nn.init.normal_(net.field.head[-1].weight,std=.01)
        old.load_state_dict(net.state_dict(),strict=True)
        data = tuple(torch.randn(2,256,dtype=torch.complex64) for _ in range(5))
        torch.testing.assert_close(net.recover(data),old.recover(data),rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
