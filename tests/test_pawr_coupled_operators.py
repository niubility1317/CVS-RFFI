from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_coupled_operators as h


class CoupledTest(TestCase):
    def setUp(self):
        torch.manual_seed(22)

    def test_same_rule_after_role_exchange(self):
        for n in (32,128):
            axis=.003*torch.randn(3,8,n,dtype=torch.complex64)
            x=.2*torch.randn(3,5,8,n,dtype=torch.complex64)
            i=torch.tensor([0,1,1])
            v,p,w=h.contribution(axis,x,i)
            reverse,r,q=h.contribution(axis,x[:,[1,0,2,4,3]],1-i)
            for k in ("cooperate","other","phase","reverse","wider","swap"):
                torch.testing.assert_close(v[k],reverse[k])
            torch.testing.assert_close(w,q)
            torch.testing.assert_close(p.flip(1),r)
            torch.testing.assert_close(v["only_d"],reverse["only_g"])
            torch.testing.assert_close(v["cooperate"]-p[:,1],v["natural_d"])
            torch.testing.assert_close(v["cooperate"]-p[:,0],v["natural_g"])
            for k in ("cooperate","only_d","only_g","matched_axis_d","matched_axis_g","phase"):
                torch.testing.assert_close(h.rms(v[k]),h.rms(axis),rtol=1e-5,atol=1e-7)

    def test_opposed_evidence_and_no_peer(self):
        axis=.003*torch.randn(2,8,32,dtype=torch.complex64)
        axis[1]=0.
        b=torch.randn_like(axis)*.25
        zeros=torch.zeros_like(b)
        fields=torch.stack((b,-b,zeros,zeros,zeros),1)
        table,parts,w=h.contribution(axis,fields,torch.tensor([0,1]))
        self.assertEqual(float(w.max()),0.)
        self.assertEqual(float(parts[0,0].abs().amax()),0.)
        self.assertEqual(float(table["cooperate"][1].abs().amax()),0.)
        table,parts,w=h.contribution(axis,torch.zeros_like(fields),torch.tensor([0,1]))
        torch.testing.assert_close(table["cooperate"],axis)
        self.assertEqual(float(parts.abs().amax()),0.)

    def test_writes_are_counted_on_current_reference(self):
        n=3
        result=torch.ones(n,len(h.NAMES),dtype=torch.bool)
        result[0,h.NAMES.index("only_d")]=False
        result[1,h.NAMES.index("only_g")]=False
        zero=torch.zeros(n,dtype=torch.long)
        one=torch.ones_like(zero)
        enabled=one.bool()
        amp=torch.ones(n,2)
        base=torch.ones(n,7,dtype=torch.bool)
        ref=h.summary([(base,result,zero,enabled,~enabled,amp,torch.zeros(n,10,3),
                        one,enabled,one.float(),amp)],"wisig")
        self.assertEqual(ref["usage"],[3,0])
        self.assertEqual(ref["center_usage"],[0,3])
        self.assertEqual(ref["active_count"],3)
        self.assertEqual(ref["writes"],0)
        self.assertEqual(ref["matched"][0]["delta"],1)
        self.assertEqual(ref["matched"][1]["delta"],1)
        self.assertEqual(ref["cycle_movement"],[3.,3.])
