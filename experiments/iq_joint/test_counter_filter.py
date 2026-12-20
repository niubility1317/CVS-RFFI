import unittest
import torch
import counter_filter as m
import counter_filter_run as r
import window_action
from balanced_modes import Controller,Editor


class CounterFilterTests(unittest.TestCase):
    def test_inputs_and_group_ownership(self):
        for i,key in enumerate(m.ARMS):
            for side in ("lora","wisig"):
                q=r.metadata(side,key)
                self.assertFalse(set(q)&{"history","fields","params","trainable","pack_params","seconds","peak_MiB"})
                self.assertEqual(q['pair_memory'],i%20 in (2,3) or i%20>=13)
                self.assertEqual(q['origin'],"CFL"+str(i//20*20))
                self.assertEqual(q['source_field'],"CPK"+str(i//20*8))
                self.assertEqual(q['batch'],146 if i%20>=18 else 74)
                self.assertTrue(all('/'+side+'/' in f for f in q['sources']))
                self.assertTrue(q['sources'][-1].endswith("r150/"+side+"/"+q['source_field']+"/final.pt"))
                self.assertFalse(q['target_reads'] or q['U_label_reads'] or q['f_updated'])
        for side,key in [('mixed','CFL0'),('lora','BMR0'),('wisig','CFL1')]:
            with self.assertRaises(ValueError):
                r.run('train',side,key)

    def test_realized_noise_targets_and_no_circular_wrap(self):
        x=torch.ones(2,256,dtype=torch.complex64)
        edge=torch.zeros_like(x)
        edge[:,0]=1
        self.assertEqual(float(m.lag(edge,-1).abs().sum()),0.)
        self.assertTrue((m.lag(edge,24)[:,24]==1).all())
        t=r.tile_targets((x+1j*x,x,x,x,x))
        torch.testing.assert_close(t[:,0],torch.full_like(t[:,0],.5))
        torch.testing.assert_close(t[:,3],torch.ones_like(t[:,3]))
        self.assertEqual(float(t[:,1:3].abs().sum()),0.)
        self.assertEqual(float(r.tile_targets((x,x,x,x,x)).abs().sum()),0.)

    def test_memory_detached_and_one_sided_only(self):
        p=torch.tensor([[1.,0.,-3.]]*74)
        z=(p+torch.tensor([0.,.25,0.])).requires_grad_()
        mem=[]
        cost,added=r.history_loss(z,p,mem)
        self.assertEqual(float(cost+added),0.)
        q=p[:,[1,0,2]]
        zz=(q+torch.tensor([0.,.25,0.])).requires_grad_()
        cost,added=r.history_loss(zz,q,mem)
        self.assertGreater(float(added),0.)
        self.assertAlmostEqual(float(cost),.25**2)
        cost.backward()
        self.assertIsNone(z.grad)
        self.assertGreater(float(zz.grad.abs().sum()),0.)
        self.assertEqual(float(zz.grad[72:].abs().sum()),0.)
        for _ in range(9):
            r.history_loss(z,p,mem)
        self.assertEqual(len(mem),8)
        self.assertTrue(all(not v.requires_grad for v in mem))

    def test_protection_only_affects_supported_baseline_only(self):
        now=torch.zeros(5,requires_grad=True)
        a=torch.tensor([True,True,False,True,True])
        raw=torch.tensor([False,True,True,False,False])
        base=torch.tensor([.2,.2,-.2,.2,.001])
        r.protection(now,base,a,raw,torch.tensor([1.,1.,1.,0.,1.])).backward()
        self.assertLess(float(now.grad[0]),0.)
        self.assertEqual(float(now.grad[1:].abs().sum()),0.)

    def test_redraw_has_no_clean_controls(self):
        w=torch.randn(74,2,16)
        other=r.prior.twin_center(w[:72],clean_controls=0)
        torch.testing.assert_close(other,r.prior.twin_center(w))
        for n in (71,73,74):
            with self.assertRaises(ValueError):
                r.prior.twin_center(w[:n],clean_controls=0)

    def test_recipient_agreement_required(self):
        q=torch.ones(72)
        delta=.05*q
        delta[[1,37,38]]=-.05
        q[39]=.1
        ok,bad=r.verify_pair(delta,torch.zeros_like(q),q)
        self.assertEqual(ok[:4].tolist(),[True,False,False,False])
        self.assertEqual(bad[:4].tolist(),[False,True,False,False])
        self.assertTrue((ok[:36]==ok[36:]).all())
        self.assertFalse((ok&bad).any())

    def test_filter_is_local_to_packet_and_differentiable(self):
        torch.manual_seed(72)
        act=window_action.Actions()
        act.add_direction()
        orig=Editor(act,Controller(False),Controller(True),1)
        model=m.Editor(19,orig,m.Filter())
        a=torch.randn(4,256,dtype=torch.complex64)
        d=.01*torch.randn(4,2,256,dtype=torch.complex64)
        x=(torch.randn(4,352),torch.randn(4,16,60),torch.randn(4,16,256),
           torch.randn(4,6,256,dtype=torch.complex64))
        features=(*x,m.tap_basis(x))
        torch.testing.assert_close(model(a,d,features)[0],orig(a,d,x)[0])
        with torch.no_grad():
            model.adaptive.taps.weight.normal_(0.,.12)
            model.adaptive.scale.weight.normal_(0.,.1)
        value=model.details(a,d,features)
        candidate=model(a[:1],d[:1],tuple(t[:1] for t in features))[0]
        torch.testing.assert_close(candidate,value[0][:1],rtol=.0001,atol=1.e-5)
        torch.testing.assert_close(value[0],window_action.gain_edit(a,d,value[1])+value[2])
        self.assertTrue((r.energy(value[3]/m.rms(a)).sqrt()<.05001).all())
        value[0].abs().mean().backward()
        for layer in (model.adaptive.taps,model.adaptive.scale,model.adaptive.damage,model.adaptive.status):
            self.assertGreater(float(layer.weight.grad.norm()),0.)
