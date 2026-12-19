import unittest
import torch
import local_fusion as m
import local_fusion_run as r


class LocalFusionTests(unittest.TestCase):
    def test_negative_protocol_and_reused_side(self):
        for side in ("wisig","lora"):
            for index in (0,1,2,3,6):
                with self.assertRaises(ValueError):
                    r.policy_set(None,None,None,side,[],index)
            for key in m.ARMS:
                meta=r.metadata(side,key)
                self.assertEqual(meta["seed"],2026124201)
                self.assertTrue(meta["bank"].endswith("r148/"+side))
                self.assertIn("/"+side+"/PDV0/",meta["sources"][-1])
                self.assertFalse(any(meta[k] for k in ("target_reads","U_label_reads","f_updated")))
                self.assertIn(key,m.group(key))
        with self.assertRaises(ValueError):
            r.run("predict","lora","LCF1")
        with self.assertRaises(ValueError):
            r.run("shard0","wisig","LCF0")

    def test_local_gain_is_differentiable_and_packet_local(self):
        torch.manual_seed(97)
        field=m.LocalField()
        for n in (256,8192):
            a=torch.randn(3,n,dtype=torch.complex64)
            d=m.project(a,.01*torch.randn(3,2,n,dtype=torch.complex64))
            y=a+torch.randn_like(a)*.5
            level=torch.randn(3,16)
            with torch.no_grad():
                field.blend[-1].weight.zero_()
            initial=field.fuse(y,a,d,level,True)
            torch.testing.assert_close(initial,.5*d.sum(1),atol=1.e-7,rtol=.0001)
            field.zero_grad()
            initial.abs().square().sum().backward()
            self.assertGreater(float(field.blend[-1].weight.grad.norm()),0.)
            with torch.no_grad():
                field.blend[-1].weight.normal_()
                full=field.fuse(y,a,d,level,True)
                self.assertGreater(float((full-initial).norm()),1.e-5)
                torch.testing.assert_close(field.fuse(y[:1],a[:1],d[:1],level[:1],True),
                                           full[:1],atol=2.e-6,rtol=.002)

    def test_split_calibration_excludes_clean_reference(self):
        class Constant(m.Selector):
            def forward(self,x):
                return x.new_zeros(len(x),m.N,5)
        scenes=torch.arange(7).repeat_interleave(torch.tensor([4,4,8,4,4,12,1])).repeat(24)
        ids=torch.arange(24).repeat_interleave(37)
        states=torch.zeros(len(ids),m.N,dtype=torch.long)
        states[:,4]=torch.where(scenes==6,1,torch.where((ids==0)&(scenes==5),2,0))
        x=torch.zeros(len(ids),1)
        data=x,states,ids,scenes,x.expand(-1,5)
        mixed=Constant()
        split=m.Calibration()
        r.calibrate(mixed,data,True)
        r.calibrate(mixed,data,False,split)
        self.assertGreater(float(mixed.lower[4,0]),0.)
        self.assertAlmostEqual(float(split.utility[4,0]),-1./144.,places=6)
        self.assertEqual(len(r.subset(data,False)[0]),24*36)
        self.assertEqual(len(r.subset(data,True)[0]),24*37)
        scores=torch.full((2,5,4),-1.)
        scores[:,4,0]=1.
        self.assertEqual(m.select("LCF4",scores).tolist(),[5,5])
        for key in ("LCF5","LCF6","LCF7"):
            self.assertEqual(m.select(key,scores).tolist(),[0,0])

    def test_twins_swap_without_cross_packet_or_clean(self):
        z=torch.zeros(74,6,2)
        z[:,:,0]=3
        z[0,4]=torch.tensor([0.,5.])
        z[36,:,1]=10
        z[72:,0,1]=18
        reference=r.twin_support(z,2)
        self.assertGreater(float(reference[0,3]),.9)
        self.assertEqual(int(reference[1:].count_nonzero()),0)
        target=torch.randn(74,4,dtype=torch.complex64)
        self.assertLess(float(r.exact_difference(target,target)),0.)
        self.assertGreater(float(r.exact_difference(-target,target)),0.)
        with self.assertRaises(ValueError):
            r.exact_difference(target[:-1],target[:-1])

    def test_fusion_only_event_ranks_above_failed_actions(self):
        logits=torch.zeros(1,5,5,requires_grad=True)
        states=torch.tensor([[0,0,0,1,0]])
        r.event_loss(logits,states,torch.zeros(1,5)).backward()
        self.assertLess(float(logits.grad[0,3,4]),0.)
        self.assertTrue((logits.grad[0,[0,1,2,4],4]>0).all())
        self.assertEqual(float(r.event_loss(logits,states*0,torch.zeros(1,5))),0.)
