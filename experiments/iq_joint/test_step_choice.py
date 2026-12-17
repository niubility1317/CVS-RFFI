import unittest
import torch
from step_choice import (ARMS,ACTIONS,FEATURES,Utility,first,group,config,objective,
                         select,mask_for,choose,new_moves,combine_features,av)
from step_choice_run import check_input,metadata,run
from panel import SCREEN_ARMS
from predict import modes


class StepTests(unittest.TestCase):
    def test_independent_amplitudes(self):
        z=torch.ones(2,32,dtype=torch.complex64)
        d=torch.ones(2,4,32,dtype=torch.complex64)
        p=torch.tensor([.01,.8])
        v=new_moves(z,d,p,torch.zeros(2))
        self.assertEqual(v.shape,(2,20,32))
        torch.testing.assert_close(v[:,:,0].real.reshape(2,4,5)[:,:,:4],
            torch.tensor([-1.,.5,1.,2.]).expand(2,4,4))
        torch.testing.assert_close(v[:,4::5,0].real,p[:,None].expand(2,4))
        expected=[8,8,24,32,60,20,60,60]
        for i,n in enumerate(expected):
            allowed=mask_for(config(ARMS[i])["rule"],"cpu")
            self.assertEqual(int(allowed.sum()),n)
            if i<4:
                self.assertFalse(allowed[:20].any())
        self.assertEqual(torch.where(mask_for("probability","cpu"))[0].tolist(),list(range(24,60,5)))

    def test_preserve_incumbent_or_abstain(self):
        v=torch.zeros(5,4,ACTIONS)
        v[:,:,1]=.1
        v[:,:,20]=.2
        v[0,1,20]=.09
        v[:,2,20]=.1
        v[:,3,20]=-.3
        v[:,3,1]=-.2
        old=torch.full((4,),2,dtype=torch.long)
        a=select("challenge",v,old)
        b=select("protected",v,old)
        self.assertEqual(a[:3].argmax(1).tolist(),[20,20,1])
        self.assertEqual(b[:3].argmax(1).tolist(),[20,1,1])
        self.assertEqual(int(a[3].sum()+b[3].sum()),0)
        self.assertEqual(int(select("all",v*0,old).sum()),0)

    def test_no_excluded_fold_gradient(self):
        n=100
        x=torch.randn(5,n,ACTIONS,4,requires_grad=True)
        prior=torch.arange(n)%2==0
        rx=torch.arange(n)%5
        label=torch.arange(n)%6
        t=torch.zeros(n,ACTIONS,2)
        t[:,1,0]=1+prior.float()
        for key in ARMS[::8]:
            val,_=objective(x,t,prior,rx,label,config(key))
            g=torch.autograd.grad(val,x)[0]
            self.assertTrue(g.isfinite().all())
            self.assertGreater(float(g.abs().sum()),0)
            self.assertEqual(int(g[rx,torch.arange(n)].count_nonzero()),0)

    def test_same_packet_and_checked_source_identity(self):
        x=torch.randn(5,20,av.FEATURES)
        data=combine_features(x,x+1,x+2)
        self.assertEqual(data.shape,(5,ACTIONS,FEATURES))
        torch.testing.assert_close(data[:,:20,:av.FEATURES],x)
        n=Utility("STC24")
        torch.testing.assert_close(n(data)[:,:1],n(data[:1]),atol=.00001,rtol=.0001)
        info=torch.arange(20).reshape(5,4)
        with self.assertRaises(ValueError):
            check_input(x,info,info.roll(1,0))
        with self.assertRaises(ValueError):
            check_input(x[:,:19],info,info)

    def test_owner_and_separation(self):
        self.assertEqual(sum((group(k) for k in ARMS[::8]),()),ARMS)
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            for s in ("wisig","lora"):
                m=metadata(s,key)
                self.assertEqual(m["reader_seed"],2026092701 if s=="wisig" else 2026092702)
                self.assertEqual(m["updates"],4800 if key==first(key) else 0)
                self.assertEqual(len(m["sources"]),11)
                self.assertTrue(all("/"+s+"/" in (z+"/") for z in m["sources"]+[m["bank"],m["original_bank"]]))
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"])
        for bad in (("score","lora","STC1"),("train","wisig","STC1"),
                    ("predict","lora","MDR0"),("shard8","wisig",None),("smoke","unknown",None)):
            with self.assertRaises(ValueError):
                run(*bad)
