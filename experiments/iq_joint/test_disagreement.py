import unittest
import torch
import disagreement as m
import disagreement_run as r
import window_action
from balanced_modes import Controller,Editor


class DisagreementTests(unittest.TestCase):
    def test_inputs_and_group_ownership(self):
        for i,key in enumerate(m.ARMS):
            for side in ("lora","wisig"):
                q=r.metadata(side,key)
                self.assertFalse(set(q)&{"history","fields","params","trainable","pack_params","seconds","peak_MiB"})
                self.assertEqual(q['conditional'],i%20>=4)
                self.assertEqual(q['origin'],"DSR"+str(i//20*20))
                self.assertEqual(q['source_field'],"CPK"+str(i//20*8))
                self.assertEqual(q['batch'],146 if i%20>=16 else 74)
                self.assertTrue(all('/'+side+'/' in f for f in q['sources']))
                self.assertTrue(q['sources'][-1].endswith("r150/"+side+"/"+q['source_field']+"/final.pt"))
                self.assertFalse(q['target_reads'] or q['U_label_reads'] or q['f_updated'])
        for side,key in [('mixed','DSR0'),('lora','CFL0'),('wisig','DSR1')]:
            with self.assertRaises(ValueError):
                r.run('train',side,key)

    def test_direction_and_mass_are_conditionally_normalized(self):
        raw=torch.tensor([[0.,2.,-1.],[80.,-80.,80.],[-70.,70.,-70.]])
        lp=m.factorized_log_prob(raw)
        torch.testing.assert_close(lp.exp().sum(1),torch.ones(3))
        torch.testing.assert_close(lp[:,1]-lp[:,2],raw[:,1])
        torch.testing.assert_close(lp[:,3]-lp[:,0],raw[:,2])
        self.assertTrue(torch.isfinite(lp).all())
        self.assertEqual(lp.argmax(1).tolist(),[1,2,0])

    def test_conditional_direction_excludes_agreements_and_empty_masks(self):
        logits=torch.zeros(4,3,requires_grad=True)
        cfg=m.config(m.ARMS[5])
        loss=r.state_loss(m.factorized_log_prob(logits),torch.arange(4),torch.ones(4),cfg)
        loss.backward()
        self.assertLess(float(logits.grad[1,1]),0.)
        self.assertGreater(float(logits.grad[2,1]),0.)
        torch.testing.assert_close(logits.grad[[0,3],1],torch.zeros(2))
        one=r.state_loss(m.factorized_log_prob(logits),torch.full((4,),3),torch.ones(4),cfg)
        self.assertTrue(torch.isfinite(one))
        off=r.state_loss(m.factorized_log_prob(logits),torch.arange(4),torch.zeros(4),cfg)
        self.assertEqual(float(off),0.)

    def test_rank_is_local_to_two_draws_without_clean_exposure(self):
        logits=torch.zeros(74,4,requires_grad=True)
        gap=torch.zeros(74)
        gap[0]=1.
        gap[73]=10.
        r.twin_rank(logits,gap,torch.ones(74)).backward()
        self.assertLess(float(logits.grad[0,1]),0.)
        torch.testing.assert_close(logits.grad[0],-logits.grad[36])
        self.assertEqual(int((logits.grad.abs().sum(1)>0).sum()),2)

    def test_negative_only_and_positive_only_are_disjoint(self):
        coeff=torch.full((72,6,16),.003,requires_grad=True)
        ok,bad=torch.arange(72)==0,torch.arange(72)==1
        target=torch.zeros_like(coeff)
        target[0]=.008
        for kind,indices in [('veto',[1]),('imitate',[0]),('both',[0,1])]:
            v=r.verified_cost(kind,coeff,target,ok,bad)
            grad=torch.autograd.grad(v,coeff)[0]
            self.assertEqual(torch.where(grad.abs().sum((1,2))>0)[0].tolist(),indices)
            if 0 in indices:self.assertLess(float(grad[0].mean()),0.)
            if 1 in indices:self.assertGreater(float(grad[1].mean()),0.)

    def test_innovation_coefficients_and_single_packet(self):
        torch.manual_seed(250)
        template=window_action.Actions()
        template.add_direction()
        base=Editor(template,Controller(False),Controller(True),15)
        a=torch.randn(5,256,dtype=torch.complex64)
        d=.01*torch.randn(5,2,256,dtype=torch.complex64)
        x=(torch.randn(5,352),torch.randn(5,16,60),torch.randn(5,16,256),
           torch.randn(5,6,256,dtype=torch.complex64))
        bands=m.detail_basis(a,x)
        f=(*x,bands)
        self.assertEqual(float(r.projection_target(a,bands,a).abs().sum()),0.)
        quiet=a+.005j*bands[:,0]*m.rms(a)
        fit=r.projection_target(a,bands,quiet)
        self.assertTrue(torch.isfinite(fit).all())
        self.assertGreater(float(fit[:,3].mean()),0.)
        net=m.Editor(19,base,m.Evidence())
        torch.testing.assert_close(net(a,d,f)[0],base(a,d,x)[0])
        with torch.no_grad():
            net.adaptive.scale.weight.normal_(0,.1)
            net.adaptive.coeff.weight.normal_(0,.1)
        change,w,extra,*_=net.details(a,d,f)
        torch.testing.assert_close(change,window_action.gain_edit(a,d,w)+extra)
        impulse=net(a[:1],d[:1],tuple(t[:1] for t in f))[0]
        torch.testing.assert_close(change[:1],impulse,rtol=.0001,atol=.00001)
        change.abs().mean().backward()
        for layer in (net.adaptive.coeff,net.adaptive.tree,net.adaptive.front[0]):
            self.assertGreater(float(layer.weight.grad.norm()),0.)
