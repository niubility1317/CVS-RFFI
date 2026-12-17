import unittest
from unittest.mock import patch
import torch
import bindings as b
from identity_repair import ARMS,Editor,identity,gradient,strata,balance,physical
from identity_repair_run import run,metadata,reference
from predict import modes


class IdentityRepairTests(unittest.TestCase):
    def test_packet_and_open_innovation(self):
        torch.manual_seed(109)
        for n in b.N.values():
            net=Editor()
            x=torch.randn(3,6,n,dtype=torch.complex64)
            self.assertEqual(int(torch.count_nonzero(net(x))),0)
            with torch.no_grad():
                net.out[0][-1].weight.normal_(0,.002)
                net.out[1][-1].weight.normal_(0,.002)
                x[:,1]=x[:,4]=0
                out=net(x)
                self.assertGreater(float(out.abs().sum()),0.)
                torch.testing.assert_close(out[:1],net(x[:1]),rtol=2.e-4,atol=1.e-5)

    def test_keep_rescue_and_clean_are_separate(self):
        yes=torch.tensor([[3.,0.]]).repeat(5,1)
        no=yes.flip(1)
        raw,prior=no.clone(),no.clone()
        raw[2:]=yes[2:]
        prior[1::2]=yes[1::2]
        args=strata(yes,raw,prior,torch.zeros(5,dtype=torch.long),torch.tensor([0,1,2,3,24]))
        self.assertEqual(args[-1].tolist(),list(range(5)))
        inputs=(yes,None,None,*args)
        keep=identity("keep",(no,None,None),inputs)
        rescue=identity("rescue",(no,None,None),inputs)
        self.assertEqual((keep>0).tolist(),[False,True,True,True,True])
        self.assertEqual((rescue>0).tolist(),[True,False,False,False,False])
        torch.testing.assert_close(keep+rescue,identity("both",(no,None,None),inputs))
        self.assertEqual(float(identity("both",(yes,None,None),inputs).sum()),0.)

    def test_group_balancing_precedes_chunking(self):
        code=torch.arange(78)%5
        code[:45]=0
        lab=torch.zeros_like(code)
        signals=torch.randn(78,2,requires_grad=True)
        targets=[signals.detach(),signals.detach(),signals.detach(),lab,lab+1.,lab+1.,code]
        def ref(u):
            return u,None,None
        value,g=gradient("both",ref,lambda x:x,signals,targets)
        w=balance(code)
        for j in range(5):
            self.assertAlmostEqual(float(w[code==j].sum()),.2,places=5)
        full=(w*identity("both",ref(signals),targets)).sum()
        torch.testing.assert_close(value,full)
        torch.testing.assert_close(g,torch.autograd.grad(full,signals)[0])

    def test_replay_matched_signal(self):
        x=torch.randn(100,256,dtype=torch.complex64)
        x[24:48]=x[:24]
        scale=torch.ones(100,1)
        self.assertEqual(float(physical(x,x,x,scale)),0.)
        shifted=x.clone()
        shifted[24:48]=x[24:48].roll(1,0)
        self.assertGreater(float(physical(shifted,shifted,shifted,scale)),0.)

    def test_reject_wrong_contract_or_truth_location(self):
        for k in ARMS:
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in b.SIDES)
            for name in ("source","parent","sources","reader_seed","bank","paired_bank"):
                self.assertNotEqual(a[name],c[name])
            self.assertFalse(a["f_updated"] or c["target_reads"] or c["U_label_reads"])
        for args in (("train","wisig","NRT0"),("score","lora",ARMS[0]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
        with patch("identity_repair_run.torch.load",return_value={"index":0,"meta":metadata("lora",ARMS[0])}):
            with self.assertRaises(ValueError):
                reference("wisig",0)
