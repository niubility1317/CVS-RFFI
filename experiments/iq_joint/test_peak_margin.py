import unittest
import torch
import peak_margin as m
import peak_margin_run as r


class PeakMarginTests(unittest.TestCase):
    def test_cohorts_and_checkpoint_lineage(self):
        for side in ("lora","wisig"):
            for key in m.ARMS:
                meta=r.metadata(side,key)
                self.assertTrue(meta["bank"].endswith("r148/"+side))
                self.assertTrue(meta["sources"][-1].endswith("/"+side+"/PDV0/final.pt"))
                self.assertEqual(meta["steps"],3000 if m.ARMS.index(key)>=48 else 2400)
                self.assertFalse(any(meta[k] for k in ("f_updated","target_reads","U_label_reads")))
            with self.assertRaises(ValueError):
                r.run("train",side,"CPK1")
            with self.assertRaises(ValueError):
                r.run("predict",side,"LCF0")
        with self.assertRaises(ValueError):
            r.run("train","mixed","CPK0")

    def test_rank_is_local_and_heads_are_independent(self):
        torch.manual_seed(94)
        editor=m.Editor()
        for n in (256,8192):
            a=torch.randn(3,n,dtype=torch.complex64)
            y=a+torch.randn_like(a)
            d=m.project(a,.01*torch.randn(3,2,n,dtype=torch.complex64))
            x=m.statistics(y,a,d,torch.randn(3,352),torch.randn(3,16))
            self.assertEqual(x.shape,(3,16,366))
            g,h=editor.gains
            control=g(x,a,d)[0]
            torch.testing.assert_close(control,.5*d.sum(1))
            with torch.no_grad():
                h.up.weight.normal_()
            change,code,_=h(x,a,d)
            self.assertEqual(code.shape,(3,16,8))
            torch.testing.assert_close(h(x[:1],a[:1],d[:1])[0],change[:1],rtol=.002,atol=2.e-6)
            torch.testing.assert_close(g(x,a,d)[0],control)
            self.assertGreater(float((change-control).norm()),.0001)
            h.zero_grad()
            change.abs().sum().backward()
            self.assertGreater(float(h.trunk[0].weight.grad.norm()),0.)

    def test_signed_peak_gradient_direction(self):
        prior=torch.tensor([[[1.,.9,.2]]]).expand(3,-1,-1)
        scores=torch.tensor([[[.98,1.,.3]],[[.98,1.,.3]],[[1.,.99,.3]]],requires_grad=True)
        influence=torch.tensor([[1.],[-1.],[-1.]])
        val,rate,helpful,harmful=r.signed_peak_loss(scores,prior,influence,"signed",torch.ones(3))
        self.assertAlmostEqual(float(rate),2/3)
        self.assertAlmostEqual(float(helpful),1/3)
        self.assertAlmostEqual(float(harmful),1/3)
        val.backward()
        self.assertLess(float(scores.grad[0,0,1]),0.)
        self.assertGreater(float(scores.grad[1,0,1]),0.)
        self.assertEqual(int(scores.grad[2].count_nonzero()),0)

    def test_paired_replay_coverage_and_separation(self):
        records=torch.zeros(2700,4,dtype=torch.long)
        records[:,0]=torch.arange(150).repeat_interleave(18)
        records[:,3]=torch.arange(6).repeat_interleave(torch.tensor([2,2,4,2,2,6])).repeat(150)
        for hard in (True,False):
            idx,pair=r.replay_slots(records,torch.Generator().manual_seed(17),hard)
            self.assertEqual(len((idx+2700*pair).unique()),2700)
            self.assertTrue((pair>0).all())
            self.assertTrue(torch.equal(records[idx,0],records[:,0]))
            per=torch.nn.functional.one_hot(records[idx,3],6).reshape(150,18,6).sum(1)
            expected=torch.tensor([1,1,6,1,1,8] if hard else [2,2,4,2,2,6])
            self.assertTrue(torch.equal(per,expected.expand_as(per)))
        with self.assertRaises(ValueError):
            r.replay_slots(records*0,torch.Generator(),True)

    def test_pair_cost_is_invariant_to_constant_bias(self):
        torch.manual_seed(19)
        a=torch.randn(8,6)
        y=a.argmax(1)
        self.assertLess(float(r.pair_cost(a+5.,a,y)),1.e-9)
        change=torch.nn.functional.one_hot(y,6)
        self.assertGreater(float(r.pair_cost(a+change,a,y)),0.)

    def test_all_readouts_have_distinct_action_ids(self):
        waves=torch.randn(4,8,256,dtype=torch.complex64)
        weights=torch.randn(4,2,2,16)
        for i,key in enumerate(m.group("CPK56")):
            out,order=m.choose(key,waves[:,0],waves,weights)
            self.assertTrue(torch.equal(out,waves[:,i]))
            self.assertEqual(order[:,0].tolist(),[i+1]*4)
