import unittest
import torch
import conditional_choice as q
from test_packet_choice import TinyBackbone


class ConditionalChoiceTests(unittest.TestCase):
    def test_prior_and_conditioning(self):
        logits = torch.zeros(2,13,requires_grad=True)
        prior = torch.tensor(.2)
        # Uniform conditional odds recover the source base error prior.
        torch.testing.assert_close(q.conditional_effects(logits,prior),torch.full((2,6),-.3))
        hits = torch.tensor([[False,True,False,False,True,True,False],
                             [True,False,True,True,False,True,False]])
        q.objective(logits,hits,prior).backward()
        self.assertTrue((logits.grad[0,7:]==0).all() and (logits.grad[1,1:7]==0).all())
        self.assertLess(logits.grad[0,1],0)
        self.assertLess(logits.grad[1,7],0)

    def test_exposure_bound_and_ties(self):
        hits = torch.ones(8,7,dtype=torch.bool)
        values = torch.arange(8.).unsqueeze(1).repeat(1,6)
        with self.assertRaises(ValueError):
            q.threshold(values,hits)
        hits[:2,0] = False
        self.assertEqual(int(q.select(values,q.threshold(values,hits)).count_nonzero()),2)
        values[5:]=5
        self.assertEqual(int(q.select(values,q.threshold(values,hits)).count_nonzero()),0)
        self.assertEqual(float(q.threshold(-values,hits)),0.)

    def test_individual_prediction(self):
        for n in (256,8192):
            net = q.Recovery("CSP1",TinyBackbone(),n).eval()
            y = torch.randn(3,n,dtype=torch.complex64)
            net.cutoff.fill_(.01)
            z,_ = q.grouped({net.key:net},y)
            torch.testing.assert_close(z[net.key][:1],net(y[:1]),rtol=.001,atol=.001)
            self.assertTrue(all(p.requires_grad==name.startswith("policies.") for name,p in net.named_parameters()))


if __name__=="__main__":
    unittest.main()
