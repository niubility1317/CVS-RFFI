import unittest
import numpy as np
import torch
import action_control as m
import action_control_run as r
import window_action


class ActionControlTests(unittest.TestCase):
    def test_contract_and_packet_partition(self):
        for i,key in enumerate(m.ARMS):
            for side in ('wisig','lora'):
                q=r.metadata(side,key)
                self.assertEqual(q["origin"],"AXC"+str(i//20*20))
                self.assertEqual(q["source_field"],"CPK"+str(i//20*8))
                self.assertEqual(q["packets"],600 if i%20<4 else 1200)
                self.assertEqual(q["steps"],q["bank_steps"]+q["control_steps"])
                self.assertFalse(q["U_label_reads"] or q["f_updated"] or q["target_reads"])
                self.assertTrue(all('/'+side+'/' in x for x in q["sources"]))
                self.assertFalse(set(q)&{"history","bank_history","fields","bank_fields","params","seconds"})
        order=np.arange(6600).reshape(8,5,165)
        a,b=r.split_ids(order)
        self.assertEqual(len(np.intersect1d(a,b)),0)
        order[1]=order[0]
        with self.assertRaises(ValueError):
            r.split_ids(order)
        for side,key in [('mixed','AXC0'),('lora','DSR0'),('wisig','AXC1')]:
            with self.assertRaises(ValueError):
                r.run("train",side,key)

    def test_state_maps_to_real_actions(self):
        logp=torch.eye(4).log()
        p=torch.ones(4,8,dtype=torch.complex64)
        d=2j*p
        w=m.action_weights('state',torch.randn(4,4),logp,torch.rand(4,3,2),1.)
        torch.testing.assert_close(m.mix((p,d),w),torch.stack((p[0]+d[0],d[1],0*p[2],p[3])))
        for i,x in enumerate((p,d,p+d,(p+d)/2)):
            fixed=torch.tensor(m.FIXED[i]).expand(4,4)
            torch.testing.assert_close(m.mix((p,d),fixed),x)

    def test_harm_changes_utility_not_hold_reference(self):
        score=torch.zeros(1,3,2)
        score[0,0]=torch.tensor([.4,.3])
        free=logp=torch.zeros(1,4).log_softmax(1)
        w=m.action_weights('direct',free,logp,score,1.)
        w2=m.action_weights('direct',free,logp,score,2.)
        self.assertGreater(float(w[0,1]),float(w[0,0]))
        self.assertLess(float(w2[0,1]),float(w2[0,0]))
        self.assertAlmostEqual(float(w2.sum()),1.,places=6)
        with self.assertRaises(ValueError):
            m.action_weights('invalid',free,logp,score,1.)

    def test_peer_loss_distinguishes_sign_and_excludes_controls(self):
        target=torch.zeros(74,3,2)
        target[0,0,0]=target[36,0,1]=.3
        target[1,1,1]=target[37,1,1]=.3
        val=torch.zeros_like(target,requires_grad=True)
        rank,harm,opp,repeat=r.peer_losses(val,target,torch.ones(74))
        self.assertAlmostEqual(float(opp),1/108)
        self.assertAlmostEqual(float(repeat),1/108)
        (rank+harm).backward()
        self.assertLess(float(val.grad[0,0,0]),0.)
        self.assertGreater(float(val.grad[36,0,0]),0.)
        self.assertGreater(float(val.grad[1,1,0]),0.)
        self.assertEqual(float(val.grad[72:].abs().sum()),0.)

    def test_reliable_hit_keeps_generator_frozen_and_policy_live(self):
        p=torch.randn(2,8,dtype=torch.complex64,requires_grad=True)
        d=torch.randn_like(p,requires_grad=True)
        w=torch.tensor([[.1,.4,.2,.3],[.4,.1,.2,.3]],requires_grad=True)
        out=m.mix(r.retain_hits((p,d),torch.tensor([True,False])),w)
        out.abs().mean().backward()
        for x in (p,d):
            self.assertEqual(float(x.grad[0].abs().sum()),0.)
            self.assertGreater(float(x.grad[1].abs().sum()),0.)
        self.assertGreater(float(w.grad[0].abs().sum()),0.)

    def test_updated_copies_are_separate_and_single_packet(self):
        torch.manual_seed(60)
        template=window_action.Actions()
        template.add_direction()
        bank=m.Bank(template)
        head=m.Readout(19,bank,m.Policy())
        with torch.no_grad():
            bank.detail.coeff.weight.normal_(0,.02)
        head.copy_from(bank)
        self.assertNotEqual(head.detail.coeff.weight.data_ptr(),bank.detail.coeff.weight.data_ptr())
        torch.testing.assert_close(head.detail.coeff.weight,bank.detail.coeff.weight)
        a=torch.randn(3,256,dtype=torch.complex64)
        d=.01*torch.randn(3,2,256,dtype=torch.complex64)
        x=(torch.randn(3,352),torch.randn(3,16,60),torch.randn(3,16,256),
           torch.randn(3,6,256,dtype=torch.complex64))
        f=(*x,m.detail_basis(a,x))
        out,w=head(a,d,f,(None,None))
        single,_=head(a[:1],d[:1],tuple(t[:1] for t in f),(None,None))
        torch.testing.assert_close(out[:1],single,rtol=1.e-4,atol=1.e-5)
        torch.testing.assert_close(w.sum(1),torch.ones(3))
        out.abs().mean().backward()
        self.assertTrue(all(p.grad is None for p in bank.parameters()))
        for v in [head.policy.tree,head.detail.coeff,head.physical.original.control.map[-1]]:
            self.assertGreater(float(v.weight.grad.norm()),0.)
