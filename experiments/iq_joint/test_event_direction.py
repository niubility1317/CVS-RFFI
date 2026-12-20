import unittest
import torch
import event_direction as m
import event_direction_run as r


class EventTests(unittest.TestCase):
    def test_single_side_and_group(self):
        for i,key in enumerate(m.ARMS):
            for side in ("wisig","lora"):
                row=r.metadata(side,key)
                self.assertEqual(row["source_prior"],"AXC"+str(i//20*20+7))
                self.assertEqual(row["origin"],"ECD"+str(i//20*20))
                self.assertEqual(row["source_field"],"CPK"+str(i//20*8))
                self.assertEqual(row["steps"],1200 if i%20>=18 else 600)
                self.assertFalse(row["U_label_reads"] or row["target_reads"] or row["f_updated"])
                self.assertTrue(all('/'+side+'/' in p for p in row["sources"]))

    def test_conditional_action_and_event_mask(self):
        good=torch.tensor([False,True])
        base=good.float()[:,None]
        p=torch.full((2,3,2),.15,requires_grad=True)
        event=m.combine(m.config("ECD3"),base,None,None,p)
        self.assertTrue((event[0]>0).all() and (event[1]<0).all())
        r.event_loss(p,torch.ones(2,3),good,torch.ones(2)).backward()
        self.assertTrue((p.grad[0,:,0]<0).all() and (p.grad[1,:,1]<0).all())
        self.assertEqual(p.grad[0,:,1].abs().sum()+p.grad[1,:,0].abs().sum(),0.)

    def test_weight_bias_correction(self):
        y=torch.zeros(100,3,dtype=torch.float64)
        y[:2]=1.
        logits=torch.logit(torch.full((100,3,2),.02,dtype=y.dtype)).requires_grad_()
        r.event_loss(logits,y,torch.zeros(100,dtype=torch.bool),torch.ones(100)).backward()
        self.assertLess(float(logits.grad.sum().abs()),1.e-12)

    def test_opposite_actions_only(self):
        t=torch.tensor([[.2,-.3,.02],[.4,.3,.2]])
        w=torch.ones(2)
        self.assertLess(r.contrast_loss(t,t,w),r.contrast_loss(-t,t,w))
        self.assertEqual(r.contrast_loss(-t,t.abs(),w),0.)

    def test_innovation_identity_and_gradient(self):
        for n in (256,8192):
            a=torch.randn(2,n,dtype=torch.complex64)
            bands=torch.randn(2,3,n,dtype=a.dtype)
            f=(None,None,None,a[:,None],bands)
            coeff=torch.zeros(2,16,16,requires_grad=True)
            basis=m.features_for_innovation(a,f)
            delta=m.synthesis(a,basis,coeff)
            torch.testing.assert_close(a+delta,a)
            delta.real.square().add(delta.real*torch.randn_like(a.real)).mean().backward()
            self.assertTrue(coeff.grad.isfinite().all() and (coeff.grad.abs().sum((0,2))>0).all())
