import unittest
import torch
from torch import nn
import fisher_edit as q
import fisher_edit_run as r


class Tests(unittest.TestCase):
    def test_fisher_and_common_offset(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        s,c=torch.randn(2,12,6)
        jac=torch.randn(12,6,16)
        x=torch.randn(12,49)
        design=q.design(s,jac,x,c,True)
        shift=q.design(s+3,jac+1,x,c-8,True)
        torch.testing.assert_close(shift,design,atol=2e-5,rtol=2e-5)
        p=.5*((s/2).softmax(1)+(c/2).softmax(1))
        H=torch.diag_embed(p)-p[:,:,None]*p[:,None]
        J=torch.cat(((jac[:,:,:,None]*x[:,None,None]).flatten(2),(c-s)[:,:,None]),2)
        w=torch.randn(785)
        a=J@w
        torch.testing.assert_close((design@w).square().sum(1),(a*(H@a[:,:,None]).squeeze(2)).sum(1),rtol=.0001,atol=.0001)

    def test_receiver_and_penalty(self):
        torch.set_num_threads(2)
        s=torch.randn(3900,6)
        c=torch.randn(300,6)
        j=torch.randn(3900,6,2)
        h=torch.randn(3900,3)
        rx=torch.arange(300)%5
        x=q.matrices(s,j,h,c,s.roll(1,1),rx)
        self.assertEqual(x.shape,(4,5,7,7))
        torch.testing.assert_close(x[:2,:,:,-1],x[2:,:,:,-1])
        self.assertTrue(((x[2:]-x[:2]).diagonal(dim1=-1,dim2=-2)[:,:,:-1]>0).all())
        c[0].add_(torch.randn(6)*4)
        y=q.matrices(s,j,h,c,s.roll(1,1),rx)
        torch.testing.assert_close(x[:,1:],y[:,1:],rtol=0,atol=0)
        with self.assertRaises(ValueError):
            q.matrices(s,j,h,c,s,rx[:-1])

    def test_gradients_and_native_packets(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            y=torch.randn(3,n,dtype=torch.complex64)
            z=y+.1*torch.randn_like(y)
            data=q.describe(y,z)
            scores,jac,context=q.slopes(data,lambda a:a[:,:6].real)
            self.assertTrue(jac.isfinite().all() and jac.abs().max()>0)
            self.assertEqual(jac.shape,(3,6,16))
            net=q.Recovery("FNG3",nn.Identity(),n)
            net.coeff.normal_()
            torch.testing.assert_close(net(y)[:1],net(y[:1]),rtol=.001,atol=.001)
            with self.assertRaises(ValueError):
                net(y.real)
        self.assertEqual(len(r.tasks()),14)
        with self.assertRaises(ValueError):
            r.signature("wisig","GMR3")


if __name__=="__main__":
    unittest.main()
