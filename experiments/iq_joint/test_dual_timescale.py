import unittest
import torch
import dual_timescale as m
import dual_timescale_run as r
from margin_transfer import STATE,LOCAL


class TimescaleTests(unittest.TestCase):
    def test_opposite_noise_only(self):
        c=torch.randn(15,2,3,6).tanh()
        f=torch.randn_like(c).tanh()
        y=r.crossed(c,f)
        torch.testing.assert_close(y[0,:,:,0]-y[0,:,:,1],c[:,1].mean(0))
        torch.testing.assert_close(y[1,:,:,2],c[:,0].var(0,unbiased=False))
        torch.testing.assert_close(y[0,:,:,3],f[:,1].mean(0))
        c[:,0,1]=1.
        f[:,0,1]=-1.
        changed=r.crossed(c,f)
        self.assertTrue(torch.equal(y[0],changed[0]))
        self.assertTrue(torch.equal(y[1,0],changed[1,0]))
        self.assertFalse(torch.equal(y[1,1],changed[1,1]))
        with self.assertRaises(ValueError):
            r.crossed(c[:14],f)

    def test_centering_and_scale(self):
        t=torch.zeros(3,6,4)
        t[:,:,2]=-.6
        a=torch.zeros(3,6,5)
        a[:,:,0]=.4
        a[:,:,3]=-.3
        a[:,:,4]=.9
        _,_,_,diff,seq=r.targets(t,a,m.config("DTS23"))
        torch.testing.assert_close(diff,torch.full_like(diff,-.5))
        torch.testing.assert_close(seq,torch.full_like(seq,.6))
        x=m.components((a[:,:,:4],a[:,:,:3],seq),m.config("DTS23"))
        self.assertTrue(((x[-1]>=0)&(x[-1]<=1)).all())
        with self.assertRaises(ValueError):
            m.config("DYN0")

    def test_observable_only_and_fold_separation(self):
        torch.manual_seed(81)
        net=m.Response()
        x=torch.randn(12,STATE)
        d=torch.randn(12,6,LOCAL)
        target=torch.zeros(12,6,4)
        target[2,3,0]=1
        target[7,3,0]=2
        target[:,:,2]=.2
        level=torch.rand(12,16)
        rx=torch.zeros(12,dtype=torch.long)
        aux=torch.rand(10,6,5)*.2
        out=net(x,d)
        first=net(x[:1],d[:1])
        for k in m.ARMS[::4]:
            cfg=m.config(k)
            torch.testing.assert_close(m.prediction(out,cfg)[:,:1],m.prediction(first,cfg))
            net.zero_grad()
            loss,stats=r.objective(net,x,d,target,level,rx,cfg,aux)
            loss.backward()
            self.assertTrue(stats.isfinite().all())
            self.assertTrue(all((p.grad[0]==0).all() for p in net.parameters()))
            self.assertEqual(bool(net.steady[0].weight.grad.abs().sum()>0),cfg["stable"])
            self.assertEqual(bool(net.down.weight.grad.abs().sum()>0),cfg["instant"])
            self.assertTrue(r.clip_folds(net).isfinite().all())

    def test_raw_detail_and_robust_selection(self):
        q=torch.zeros(5,2,6,4)
        q[...,2]=1.
        q[:,:,0,0]=.2
        q[:,:,3,0]=.4
        self.assertEqual(m.select("DTS20",q).tolist(),[1,1])
        self.assertEqual(m.select("DTS21",q).tolist(),[4,4])
        q[0,0,:,0]=-.01
        self.assertEqual(m.select("DTS23",q).tolist(),[0,4])
        q[...,3]=1.
        self.assertEqual(m.select("DTS22",q).tolist(),[0,0])
