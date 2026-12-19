import unittest
import torch
import window_action as m
import window_action_run as r


class WindowActionTests(unittest.TestCase):
    def test_same_side_frozen_sources_and_group(self):
        for i,k in enumerate(m.ARMS):
            for side in ("lora","wisig"):
                meta=r.metadata(side,k)
                self.assertEqual(meta["source_field"],"CPK"+str((i//8)*8))
                self.assertTrue(meta["bank"].endswith("r148/"+side))
                self.assertTrue(meta["sources"][-1].endswith("r150/"+side+"/"+meta["source_field"]+"/final.pt"))
                self.assertEqual(meta["rule"],m.RULES[i%8])
                self.assertFalse(any(meta[v] for v in ("f_updated","U_label_reads","target_reads")))
            self.assertIn(k,m.group(k))
        with self.assertRaises(ValueError):
            r.run("train","wisig","WAC1")
        with self.assertRaises(ValueError):
            r.run("train","lora","CPK0")
        with self.assertRaises(ValueError):
            r.run("predict","mixed","WAC0")

    def test_constrained_solver_and_near_null_inputs(self):
        torch.manual_seed(88)
        d=torch.randn(4,2,256,dtype=torch.complex64)
        d[0].zero_()
        d[1,1]=d[1,0]
        target=3*d[:,0]-d[:,1]
        w=r.oracle_weight(d,target)
        torch.testing.assert_close(w[0],torch.full((2,16),.5))
        self.assertTrue(((w>=-.5)&(w<=1.5)).all())
        x=d.reshape(4,2,16,-1)
        def loss(a):
            err=m.tiles(target)-(x*a[:,:,:,None]).sum(1)
            ridge=.01*x.abs().square().mean(3).sum(1)+1.e-9
            return r.energy(err)+ridge*(a-.5).square().sum(1)
        for alternative in [torch.full_like(w,.5),torch.full_like(w,1.5),torch.rand_like(w)*2-.5]:
            self.assertTrue((loss(w)<=loss(alternative)+1.e-4).all())

    def test_pair_order_and_clean_controls(self):
        d=torch.randn(74,2,256,dtype=torch.complex64)
        w=torch.rand(74,2,16)
        scale=torch.ones(74,1)
        confidence=torch.ones_like(w)
        with_self=r.action_loss(4,w,d,scale,w,w,confidence)
        self.assertEqual(float(sum(with_self)),0.)
        other=w.clone()
        other[:72]=w[:72].roll(36,0)
        loss=r.action_loss(4,w,d,scale,w,other,confidence)
        self.assertGreater(float(loss[2]),0.)
        other[:72]=w[:72]
        other[72:]+=1
        self.assertEqual(float(r.action_loss(4,w,d,scale,w,other,confidence)[2]),0.)
        with self.assertRaises(ValueError):
            r.action_loss(4,w[:36],d[:36],scale[:36],w[:36],w[:36],confidence[:36])

    def test_independent_direction_rejects_redundant_path(self):
        torch.manual_seed(81)
        a=torch.randn(3,256,dtype=torch.complex64)
        d=.01*torch.randn(3,2,256,dtype=torch.complex64)
        v=.7*d[:,0]-d[:,1]
        self.assertLess(float(m.independent(a,d,v).norm()/v.norm()),.002)
        u=torch.randn_like(a)
        self.assertGreater(float(m.independent(a,d,u).norm()/u.norm()),.8)

    def test_controller_packet_locality_and_initial_value(self):
        torch.manual_seed(81)
        head=m.Actions()
        head.add_direction()
        for n in (256,8192):
            a=torch.randn(3,n,dtype=torch.complex64)
            d=.01*torch.randn(3,2,n,dtype=torch.complex64)
            x=(torch.randn(3,352),torch.randn(3,16,60),torch.randn(3,16,n),
               torch.randn(3,6,n,dtype=torch.complex64))
            with torch.no_grad():
                for layer in (head.stable,head.detail[-1],head.extra[-1]):
                    layer.weight.zero_()
                out,w,f=head(a,d,x)
                torch.testing.assert_close(out,.5*d.sum(1))
                self.assertTrue((f==0).all())
                self.assertTrue((w==.5).all())
                for layer in (head.stable,head.detail[-1],head.extra[-1]):
                    layer.weight.normal_(0,.08)
            out,w,f=head(a,d,x)
            single=head(a[:1],d[:1],tuple(t[:1] for t in x))[0]
            torch.testing.assert_close(out[:1],single,rtol=.002,atol=1.e-5)
            self.assertLess(float(w.max()),1.501)
            self.assertGreater(float(w.min()),-.501)
            head.zero_grad()
            out.abs().mean().backward()
            for layer in (head.stable,head.detail[-1],head.extra[-1]):
                self.assertGreater(float(layer.weight.grad.norm()),0.)
