import unittest
from unittest.mock import patch
import torch
import dynamic_replay as m
import dynamic_replay_run as r
from margin_transfer import STATE,LOCAL


class DynamicTests(unittest.TestCase):
    def test_schedule_and_receiver_preservation(self):
        self.assertEqual(len({r.fresh_seed(i,e) for i in range(8) for e in range(1,16)}),120)
        with self.assertRaises(ValueError):
            r.fresh_seed(1,0)
        with self.assertRaises(ValueError):
            r.fresh_seed(8,1)
        ids=torch.tensor([[j,rx,0,sc] for j in range(20) for rx in range(5) for sc in range(6)])
        weight=torch.arange(len(ids))%6
        order=r.allocation(ids,weight.float(),1)
        self.assertTrue(torch.equal(ids[:,[1,3]],ids[order][:,[1,3]]))
        self.assertFalse(torch.equal(order,r.allocation(ids,weight.float(),2)))
        self.assertEqual(m.config("DYN23")['rule'],"unanimous")
        with self.assertRaises(ValueError):
            m.first("JOC0")

    def test_physical_sign_and_phase(self):
        ref=torch.randn(4,256,dtype=torch.complex64)
        error=.2*torch.randn_like(ref)
        waves=torch.stack((ref+error,ref,ref+2*error,ref+error),1)
        score=r.damage(waves,ref)
        self.assertTrue((score[:,0]>0).all() and (score[:,1]<0).all())
        self.assertEqual(score[:,2].abs().max(),0)
        torch.testing.assert_close(score,r.damage(waves*1j,ref*1j))

    def test_auxiliary_teacher_and_fold_exclusion(self):
        x,d=torch.randn(12,STATE),torch.randn(12,6,LOCAL)
        t=torch.zeros(12,6,4)
        t[2,3,0]=1
        t[5,1,0]=2
        level=torch.rand(12,16)
        extra=torch.randn(10,6,r.EXTRA)
        rx=torch.zeros(12,dtype=torch.long)
        net=m.Response()
        aux=r.FoldLinear(96,r.EXTRA)
        normal=net(x,d)
        second,_=net(x,d,auxiliary=aux)
        for a,b in zip(normal,second,strict=True):
            torch.testing.assert_close(a,b)
        for key in ('DYN12','DYN16','DYN20'):
            net.zero_grad()
            aux.zero_grad()
            cfg=m.config(key)
            loss,stats=r.objective(net,aux,x,d,t,level,rx,cfg,extra,pairs=5)
            loss.backward()
            self.assertTrue(stats.isfinite().all())
            g=aux.weight.grad
            self.assertEqual(g[0].abs().max(),0)
            self.assertEqual(bool(g[:,:,:32].norm()>0),cfg['physical'])
            self.assertEqual(bool(g[:,:,32:].norm()>0),cfg['fingerprint'])
            self.assertTrue(all((p.grad[0]==0).all() for p in net.parameters()))

    def test_retained_twin_and_fresh_slots(self):
        ids=torch.tensor([[0,0,0,1],[1,1,0,2]])
        base=[torch.arange(5)[:,None],torch.zeros(5,1),torch.zeros(5,6,4),torch.zeros(5,16),torch.tensor([0,1,0,1,0])]
        base[2][0,0,0]=2
        base[2][3,2,0]=1
        lib=[(v[:4]+10).view(2,2,*v.shape[1:]) for v in base[:4]]
        lib.append(torch.rand(2,2,6,r.EXTRA))
        with patch.object(r,'refreshed',return_value=lib):
            d,info=r.epoch_data('wisig',ids,base,m.config('DYN4'),3)
            self.assertEqual(d[0].flatten().tolist(),[0,3,12,13,4])
            self.assertEqual(info['retained'],2)
            self.assertIsNone(d[-1])
            d,info=r.epoch_data('wisig',ids,base,m.config('DYN20'),3)
            self.assertEqual(d[0].flatten().tolist(),[10,11,12,13,4])
            self.assertTrue(torch.equal(d[-1],lib[-1].flatten(0,1)))
