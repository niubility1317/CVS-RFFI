import unittest
import torch
import crossview_cycle as q
from sfx5_mobile_run import batches
from test_peer_cycle import Fake


class Tests(unittest.TestCase):
    def test_coverage_and_pair_alignment(self):
        torch.set_num_threads(2)
        for epoch in range(4):
            all_ix = []
            for a,p in batches(torch.Generator().manual_seed(epoch)):
                b = q.shift_pairs(a,p,epoch,7)
                self.assertTrue(((b[:24]%6)!=(b[24:48]%6)).all())
                torch.testing.assert_close((b[24:48]-1800)//6,p[:24])
                torch.testing.assert_close(b[-4:],a[-4:])
                all_ix.append(b)
            torch.testing.assert_close(torch.cat(all_ix).sort().values,torch.arange(3900))
            with self.assertRaises(ValueError):
                q.shift_pairs(a,p+1,epoch,7)

    def test_gradient_direction(self):
        a = torch.zeros(4,1,requires_grad=True)
        b = torch.ones(4,1,requires_grad=True)
        clean = torch.tensor([[1.,0.]]*8)
        anchor = torch.eye(2)[[0,1,0,1,1,0,0,1]]
        u,v = q.route(a,b,clean,anchor)
        (u-v).square().sum().backward()
        torch.testing.assert_close(a.grad.flatten(),torch.tensor([0.,-2.,-2.,-2.]))
        torch.testing.assert_close(b.grad.flatten(),torch.tensor([2.,0.,2.,2.]))

    def test_same_field_initialization(self):
        for n in (256,8192):
            torch.manual_seed(2026122401)
            orig = q.base.Field(n)
            torch.manual_seed(2026122401)
            plain = q.Recovery("XCH1",Fake(),n)
            mix = q.Recovery("XCH3",Fake(),n)
            for k,v in orig.state_dict().items():
                torch.testing.assert_close(v,plain.field.state_dict()[k],rtol=0,atol=0)
            mix.load_state_dict(plain.state_dict(),strict=True)
            y = torch.randn(2,n,dtype=torch.complex64)
            for k,z in q.grouped({"XCH1":plain,"XCH3":mix},y).items():
                model = mix if k=="XCH3" else plain
                torch.testing.assert_close(model(y[:1]),z[:1],rtol=.001,atol=.001)
