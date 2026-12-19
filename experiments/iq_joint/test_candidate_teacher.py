import copy
import unittest
import torch
from torch import nn
import candidate_teacher as m
import candidate_teacher_run as r


class CandidateTeacherTests(unittest.TestCase):
    def test_twin_reference_is_not_self_and_clean_is_excluded(self):
        x=torch.arange(10)
        self.assertEqual(r.counterpart(x,4).tolist(),[4,5,6,7,0,1,2,3,8,9])
        with self.assertRaises(ValueError):
            r.counterpart(x,3)
        teacher=torch.tensor([[3.,0.,0.]]).repeat(4,1)
        z=torch.tensor([[[0.,4.,0.],[4.,0.,0.],[0.,4.,0.],[0.,0.,4.]]]).repeat(4,1,1)
        y=r.labels(z,teacher,torch.ones(4),1)
        self.assertEqual(y[1][0].tolist(),[1,0,0])
        self.assertEqual(y[-1].tolist(),[False,False,True,True])
        z[1,:,:]=teacher[1]
        fresh=r.labels(z,teacher,torch.ones(4),1)
        self.assertFalse(torch.equal(y[3][0],fresh[3][0]))
        self.assertFalse(torch.equal(y[4][0],fresh[4][0]))
        self.assertTrue(torch.equal(y[0][0],fresh[0][0]))
        self.assertTrue(torch.equal(y[1][0],fresh[1][0]))

    def test_clean_veto_and_relative_utility(self):
        batch=6
        vals=torch.zeros(batch,3,3)
        vals[:,:,1]=1.
        events=torch.zeros(batch,3,4)
        events[:,:,1]=2.
        out=dict(gain=vals,events=events,other=vals,cross=vals,margin=torch.ones(batch,4),
                 clean=torch.tensor([1.,-1.]*3))
        scores=m.decision_values(out,out)
        self.assertEqual(m.select("CKD47",scores).tolist(),[0,1,0,1,0,1])
        self.assertEqual(m.select("CKD44",scores).tolist(),[0]*batch)
        self.assertEqual(m.select("CKD46",scores).tolist(),[1]*batch)

    def test_four_candidates_are_packet_local(self):
        torch.manual_seed(29)
        student=m.Assessor()
        other=copy.deepcopy(student)
        win=torch.sin((torch.arange(64)+.5)*(torch.pi/64))
        for length in (256,8192):
            wave=torch.randn((3,4,length),dtype=torch.complex64)
            out=student(m.endpoint_inputs(wave,win))
            alone=student(m.endpoint_inputs(wave[:1],win))
            for k in out:
                torch.testing.assert_close(out[k][:1],alone[k],rtol=1.e-3,atol=1.e-5)
            self.assertEqual(out['features'].shape,(3,4,4,160))
        target=r.labels(torch.randn(3,4,6),torch.randn(3,6),torch.rand(3),1)
        loss,_=r.objective(out,torch.randn_like(out['features']),target,True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(student.layers.weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in other.parameters()))

    def test_removed_old_routing_preserves_candidates(self):
        parent=nn.Module()
        parent.editor=m.fixed.Editor().eval()
        y=torch.randn(4,256,dtype=torch.complex64)
        a=torch.randn_like(y)
        with torch.no_grad():
            parent.editor.received.tap.weight.normal_(std=.05)
            parent.editor.restored.mix[-1].weight.normal_(std=.04)
            expected=parent.editor(y,a)[0]
        model=m.Recovery("CKD0",256,parent)
        actual=model.parent.editor.synthesis(y,a)[0]
        self.assertTrue(torch.equal(expected,actual))
        self.assertTrue(torch.equal(y,actual[:,0]))
        self.assertFalse(any(p.requires_grad for p in model.parent.parameters()))
        self.assertEqual(m.generator("CKD47"),"NPR40")
        with self.assertRaises(ValueError):
            m.generator("NPR40")
        with self.assertRaises(ValueError):
            r.run("train","invalid","CKD0")
        with self.assertRaises(ValueError):
            r.run("train","lora","CKD1")
