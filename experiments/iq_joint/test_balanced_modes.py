import unittest
from types import SimpleNamespace
import torch
import balanced_modes as m
import balanced_modes_run as r
import window_action
from direct_paired import project


class BalancedModeTests(unittest.TestCase):
    def test_parent_isolation_and_no_held_teacher(self):
        for i,key in enumerate(m.ARMS):
            for side in ('wisig','lora'):
                meta=r.metadata(side,key)
                self.assertEqual(meta['source_field'],'CPK'+str(i//20*8))
                self.assertEqual(meta['batch'],146 if i%20>=18 else 74)
                self.assertTrue(all('/'+side+'/' in f for f in meta['sources']))
                self.assertTrue(meta['sources'][-1].endswith('r150/'+side+'/'+meta['source_field']+'/final.pt'))
                self.assertFalse(any(meta[k] for k in ('U_label_reads','f_updated','target_reads')))
                self.assertEqual(meta['origin'],'BMR'+str(i//20*20))
        for side,key in [('mixed','BMR0'),('lora','MRL0'),('wisig','BMR1')]:
            with self.assertRaises(ValueError):
                r.run("train",side,key)

    def test_pair_direction_equalized_and_clean_ignored(self):
        p=torch.tensor([[2.,1.,-4.]]*50+[[1.,2.,-4.]]*24)
        y=p.argmax(1)
        z=p.clone()
        z[:50,0]+=.25
        z[50:72,0]-=.25
        z[72:]=200.
        center,skew,*_=r.pair_losses(z,p,y,torch.ones(74))
        self.assertGreater(float(center),0.)
        self.assertEqual(float(skew),0.)
        z[50:72,0]+=.5
        c,s,*_=r.pair_losses(z,p,y,torch.ones(74))
        self.assertGreater(float(s),.05)
        ix=[2,0,1]
        c2,s2,*_=r.pair_losses(z[:,ix],p[:,ix],p[:,ix].argmax(1),torch.ones(74))
        torch.testing.assert_close(s2,s)
        torch.testing.assert_close(c2,c)
        y[:72]=1-y[:72]
        stats=r.pair_losses(z,p,y,torch.ones(74),True)
        self.assertAlmostEqual(float(stats[-1]),22/72,places=5)

    def test_centered_backward_preserves_forward(self):
        torch.manual_seed(16)
        reader=SimpleNamespace(r=SimpleNamespace(classify_features=lambda x:x))
        h=torch.randn(6,4)
        base=torch.randn(6,4,4)
        feat=torch.randn_like(base,requires_grad=True)
        label=torch.arange(6)%4
        logits=r.centered_margins(reader,h,base,feat,label)
        torch.testing.assert_close(logits,r.prior.changed_margins(reader,h,base,feat,label))
        logits.sum().backward()
        torch.testing.assert_close(feat.grad.sum(0),torch.zeros(4,4),atol=1.e-6,rtol=0.)

    def test_modes_match_original_projection_and_initial_quarter(self):
        torch.manual_seed(62)
        a=torch.randn(5,256,dtype=torch.complex64)
        v=torch.randn_like(a)
        torch.testing.assert_close(v-m.split_modes(a,v).sum(1),project(a,v[:,None])[:,0],atol=1.e-5,rtol=1.e-4)
        soft,direct=m.Controller(False),m.Controller(True)
        template=window_action.Actions()
        template.add_direction()
        with torch.no_grad():
            template.extra[-1].weight.normal_(0,.06)
        features=(torch.randn(5,352),torch.randn(5,16,60),torch.randn(5,16,256),
                  torch.randn(5,6,256,dtype=torch.complex64))
        d=.01*torch.randn(5,2,256,dtype=torch.complex64)
        fixed=m.Editor(template,soft,direct,9)(a,d,features)
        for i in (10,11,12,13,16,17,18,19):
            op=m.Editor(template,soft,direct,i)
            out=op(a,d,features)
            if i in (10,11):
                torch.testing.assert_close(out[0],fixed[0])
            if i>=16:
                self.assertIsNone(op.gains)
            if op.control is not None:
                out[0].abs().mean().backward()
                self.assertGreater(float(op.control.map[-1].weight.grad.norm()),0.)
                with torch.no_grad():
                    op.control.map[-1].weight.normal_(0,.15)
                single=op(a[:1],d[:1],tuple(t[:1] for t in features))
                torch.testing.assert_close(single[0],op(a,d,features)[0][:1],atol=1.e-5,rtol=.0001)

    def test_peer_requires_new_evidence_and_rejects_bad_transfers(self):
        c=torch.ones(5,4,dtype=torch.complex64)
        delta=torch.tensor([.03,-.03,.001,.02,-.001])
        wave=torch.tensor([.01,.01,.01,.02,-.02])
        trust=torch.tensor([1.,1.,1.,0.,1.])
        target,valid,ok,bad=r.verify_effect(c,delta,wave,trust)
        self.assertEqual(ok.tolist(),[1,0,0,0,0])
        self.assertEqual(bad.tolist(),[0,1,0,0,1])
        self.assertEqual(valid.tolist(),[1,1,0,0,1])
        torch.testing.assert_close(target,c*ok[:,None])
        state=(None,None,None,torch.zeros(72),None,None,None,None,None,None,torch.ones(72),None,None)
        with self.assertRaises(ValueError):
            r.supported_target(None,None,None,None,state,(None,torch.ones(72)),None)
