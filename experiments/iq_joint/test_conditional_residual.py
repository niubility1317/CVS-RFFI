import unittest
import torch
import conditional_residual as m
import conditional_residual_run as r


class ConditionalResidualTests(unittest.TestCase):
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
            r.run("train","wisig","CNR1")
        with self.assertRaises(ValueError):
            r.run("train","lora","CPK0")
        with self.assertRaises(ValueError):
            r.run("predict","mixed","CNR0")

    def test_novel_arm_same_function_and_fixed_arm_no_gain_params(self):
        torch.manual_seed(19)
        template=m.previous.Actions()
        template.add_direction()
        with torch.no_grad():
            for layer in (template.stable,template.detail[-1],template.extra[-1]):
                layer.weight.normal_(0,.08)
        a=torch.randn(4,256,dtype=torch.complex64)
        d=.01*torch.randn(4,2,256,dtype=torch.complex64)
        x=(torch.randn(4,352),torch.randn(4,16,60),torch.randn(4,16,256),
           torch.randn(4,6,256,dtype=torch.complex64))
        ref=template(a,d,x)
        for i in range(8):
            op=m.Correction(template,i)
            z,w,v=op(a,d,x)
            if i==3:
                self.assertTrue(all(name.startswith("extra.") for name,_ in op.named_parameters()))
                self.assertTrue((w==.5).all())
                torch.testing.assert_close(z,.5*d.sum(1)+v)
            elif i in (1,2):
                torch.testing.assert_close(w,ref[1])
                self.assertGreater(float((v-ref[2]).norm()),1.e-5)
            else:
                for actual,expected in zip((z,w,v),ref,strict=True):
                    torch.testing.assert_close(actual,expected)
            alone=op(a[:1],d[:1],tuple(t[:1] for t in x))[0]
            torch.testing.assert_close(z[:1],alone,atol=1.e-5,rtol=.002)
            z.abs().mean().backward()
            self.assertGreater(float(op.extra[-1].weight.grad.norm()),0.)

    def test_strata_gradients_and_untrusted_samples(self):
        prior=torch.tensor([1.,1.,-1.,-1.,1.])
        raw=torch.tensor([False,True,True,False,False])
        now=torch.tensor([.1,1.2,-.2,-1.5,-.8],requires_grad=True)
        costs=r.strata_cost(now,prior,prior>0,raw,torch.tensor([1.,1.,1.,1.,0.]))
        self.assertTrue((costs.sign()==torch.tensor([1.,0.,-1.,1.])).all())
        costs.sum().backward()
        self.assertTrue((now.grad.sign()==torch.tensor([-1.,0.,-1.,-1.,0.])).all())

    def test_branch_teachers_only_agreeing_rescues(self):
        delta=torch.tensor([[-.1,.2,0.,0.],[-.1,.2,0.,0.]],requires_grad=True)
        teach=torch.tensor([[0.,0.,0.,0.],[-.5,.5,.2,0.]])
        r.branch_cost(delta,teach,torch.tensor([True,False]),torch.ones(2)).sum().backward()
        self.assertTrue((delta.grad.sign()==torch.tensor([[-1.,0.,0.,0.],[0.,-1.,-1.,0.]])).all())

    def test_no_clean_or_other_channel_in_noisy_pair(self):
        w=torch.arange(74.).view(74,1,1).expand(-1,2,16).clone()
        w[72:]=10000.
        mid=r.twin_center(w)
        self.assertEqual(len(mid),72)
        torch.testing.assert_close(mid[:36],mid[36:])
        torch.testing.assert_close(mid[:36],w[:36]+18.)
        with self.assertRaises(ValueError):
            r.twin_center(w[:72])
