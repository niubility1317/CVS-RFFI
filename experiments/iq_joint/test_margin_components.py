import unittest
import torch
import margin_components as m
import margin_components_run as r


class ComponentTests(unittest.TestCase):
    def test_equal_inputs_and_independent_actions(self):
        a=torch.ones(2,256,dtype=torch.complex64)
        e=torch.randn(2,2,256,dtype=a.dtype)
        # A helps and B harms. Full combination is neutral. Swapping them
        # must change the separate coefficients but leave common unchanged.
        scores=torch.tensor([[[0.,5.,-4.],[0.,-4.,5.],[2.,0.,0.]]])
        scores=torch.cat((scores,scores[:,[1,0,2]]))
        base,edits,c=m.proposals(a,e,scores)
        torch.testing.assert_close(c[:,0],torch.zeros(2))
        torch.testing.assert_close(c[0,1:],c[1,1:].flip(0))
        self.assertTrue(c[0,1]>.9 and c[0,2]==0)
        self.assertTrue(m.select("IDR28",c).tolist()==[0,0])
        self.assertTrue(m.select("IDR29",c).tolist()==[5,5])
        torch.testing.assert_close(m.choose("IDR29",base,edits,c)[0],a+(e*c[:,1:,None]).sum(1))
        with self.assertRaises(ValueError):
            m.config("SCW23")

    def test_margin_sign_and_confidence(self):
        teacher=torch.tensor([[4.,-1.,0.]])
        good=torch.tensor([[2.,0.,1.]])
        bad=torch.tensor([[0.,1.,2.]])
        unit=torch.ones(1)
        self.assertGreater(r.directional_cost(bad[:,None],good,teacher,unit),0.)
        self.assertLess(r.directional_cost(good[:,None],bad,teacher,unit),0.)
        self.assertEqual(r.directional_cost(bad[:,None],good,teacher,0*unit),0.)

    def test_no_mixing_and_detachment(self):
        for raw in [False,True]:
            net=m.Editor(raw)
            a=torch.randn(6,256,dtype=torch.complex64)
            y=a+.4*torch.randn_like(a)
            edits,scores,*_=net(y,a)
            self.assertEqual(float(edits.detach().abs().max()),0.)
            with torch.no_grad():
                net.mixer[-1].weight.normal_(std=.04)
                if raw:
                    net.return_path[-1].weight.normal_(std=.05)
            e,s,*_=net(y,a)
            alone,alone_s,*_=net(y[:1],a[:1])
            torch.testing.assert_close(e[:1],alone,rtol=.001,atol=1e-5)
            torch.testing.assert_close(s[:1],alone_s,rtol=.001,atol=1e-5)
            s.sum().backward()
            self.assertTrue(all(p.grad is None for n,p in net.named_parameters()
                                if not n.startswith(("guard.","value."))))

    def test_noise_pair_exclusion(self):
        for side in ("wisig","lora"):
            used=[]
            for ids,n in r.microbatches(side,"cpu"):
                self.assertTrue(torch.equal(ids[:n]+36,ids[n:2*n]))
                self.assertTrue((ids[2*n:]>=72).all())
                used.extend(ids.tolist())
            self.assertEqual(sorted(used),list(range(74)))
        with self.assertRaises(ValueError):
            r.pair_penalty(torch.zeros(3,3,3),torch.zeros(3,3),torch.zeros(3,16))
        a=torch.randn(8,256,dtype=torch.complex64)
        q=torch.randn_like(a)
        level=torch.rand(8,16)
        self.assertLess(r.paired_wave(q-a,a,q,level),0.)
        self.assertGreater(r.paired_wave(a-q,a,q,level),0.)
        with self.assertRaises(ValueError):
            r.run("train","invalid","IDR25")
        with self.assertRaises(ValueError):
            r.run("train","wisig","IDR29")
