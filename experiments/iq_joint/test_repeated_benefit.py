import unittest

import numpy as np
import torch

from panel import SCREEN_ARMS
from predict import modes
from repeated_benefit import (ARMS,RepeatedInverse,design,make_head,pair_index,
                              supervision,loss_fn)
from repeated_benefit_run import (EXTRA,DRAW_SEED,draw_ids,extra_ids,quota,metadata,run,clip_folds,subset)
from supported_repair import ValueHead,objective


class RepeatedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(71)

    def test_new_physical_packets_exclude_all_mates(self):
        nl,n=2800,27700
        mates=np.arange(n)^1
        groups=(np.arange(n)//2)%5
        first=draw_ids(groups,mates,nl,DRAW_SEED).flatten()
        excluded=np.r_[first,subset(nl,n)]
        new=extra_ids(groups,mates,nl,EXTRA)
        self.assertEqual(new.shape,(8,5,40))
        self.assertEqual(len(np.unique(new)),1600)
        self.assertFalse(np.isin(new,np.r_[excluded,mates[excluded]]).any())
        self.assertTrue(((new<nl).sum(2)==10).all())
        self.assertTrue((groups[new]==np.arange(5)[None,:,None]).all())

    def test_pair_index_shuffled_and_same_channel_excluded(self):
        ids=torch.cat((torch.arange(200),torch.arange(3000,3600))).repeat_interleave(25)
        rx=torch.arange(5).repeat_interleave(4000)
        seq=torch.arange(25).repeat(800)
        scene=torch.tensor([0,3,1,4,2,5]*2+[2,2,5,5,5,5]+[0,3,1,4,2,5,-1]).repeat(800)
        table=torch.stack((ids,rx,seq,scene),1)[torch.randperm(len(ids))]
        pair=pair_index(table)
        self.assertEqual(quota("lora",table,False)["U"]["corrupt"],86400)
        self.assertTrue(torch.equal(table[pair,0],table[:,0]))
        code=table[:,2]
        twin=(code>=18)&(code<24)
        self.assertTrue(torch.equal(table[pair[twin],2],code[twin]-12))
        cond=(code==2)|(code==8)
        idx=cond.nonzero().flatten()[0]
        table[idx,3]=0
        with self.assertRaises(ValueError):
            pair_index(table)

    def test_matched_original_and_response_labels(self):
        x=torch.randn(10,16,24)
        labels=[torch.rand(10,m,n) for m,n in ((16,9),(1,9),(1,9),(16,1),(16,1))]
        labels[2]=labels[2]-labels[2].amin(-1,True)
        rx=torch.arange(5).repeat_interleave(2)
        pair=torch.arange(10)^1
        v=ValueHead("PV1")
        q=make_head("DR1")
        q.load_state_dict(v.state_dict())
        gain,act,_=supervision(labels[1],labels[2],pair,0)
        torch.testing.assert_close(loss_fn(q(x),gain,act,rx),objective(v,v(x),x,labels,rx))
        teacher=torch.zeros(10,1,9)
        teacher[0,0,1]=.3
        teacher[2,0,0]=.3
        teacher[3,0,1]=.2
        self.assertEqual([int(supervision(labels[1],teacher,pair,j)[1].sum()) for j in range(3)],[3,1,2])

    def test_independent_attention_folds(self):
        x=torch.randn(25,16,24)
        gain=torch.randn(25,1,8)
        active=torch.ones(25,1,1)
        rx=torch.arange(5).repeat_interleave(5)
        net=make_head("DR11")
        def grads():
            net.zero_grad(set_to_none=True)
            loss_fn(net(x),gain,active,rx).backward()
            clip_folds(net,.0001)
            return torch.cat([p.grad.flatten(1) for p in net.parameters()],1)
        a=grads()
        x[:5]*=3
        b=grads()
        torch.testing.assert_close(a[0],b[0],atol=0,rtol=0)
        self.assertGreater(float((a[1:]-b[1:]).abs().sum()),0.)

    def test_same_side_and_forbidden_scoring(self):
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                m=metadata(side,key)
                self.assertTrue(m["bank"].endswith("/"+side))
                self.assertIn("/"+side+"/PM0/",m["parent"])
                self.assertFalse(m["f_updated"] or m["target_reads"] or m["U_label_reads"])
                self.assertEqual(m["epochs"]*(2400 if m["expanded"] else 800)*25,120000)
        with self.assertRaises(ValueError):
            design("DR0")
        with self.assertRaises(ValueError):
            run("score","lora","DR5")

    def test_true_one_packet_graph(self):
        for n,key in ((256,"DR1"),(8192,"DR11")):
            net=RepeatedInverse(key,n).eval()
            self.assertTrue(all(not p.requires_grad for p in net.prior.parameters()))
            net.prior.coef.normal_(std=.1)
            for part in (net.prior.cycle,net.prior.modes):
                part.basis.copy_(torch.randn_like(part.basis)/n**.5)
            x=torch.randn(2,n,dtype=torch.complex64)
            with torch.no_grad():
                y=net(x)
                graph=torch.jit.freeze(torch.jit.trace(net,x[:1],check_trace=False))
                torch.testing.assert_close(graph(x[1:]),y[1:],atol=2.e-5,rtol=1.e-4)
