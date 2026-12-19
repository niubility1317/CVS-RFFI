import unittest
import torch
import fingerprint_experts as m
import fingerprint_experts_run as r
from predict import modes


class ExpertTests(unittest.TestCase):
    def test_decision_cannot_train_generator(self):
        editor=m.Experts()
        y,a,b=torch.randn(3,6,256,dtype=torch.complex64)
        edits,scores,_=editor(y,a,b)
        self.assertEqual(edits.shape,(6,3,256))
        scores.sum().backward()
        self.assertTrue(all(p.grad is None for n,p in editor.named_parameters() if not n.startswith("decision.")))
        self.assertGreater(float(editor.decision[-1].bias.grad.norm()),0.)
        edits.abs().square().sum().backward()
        for branch in (editor.temporal,editor.nonlinear):
            self.assertGreater(float(branch.weights.grad.norm()),0.)

    def test_bounded_and_single_packet(self):
        for length in (256,8192):
            net=m.Experts().eval()
            y,a,b=torch.randn(3,4,length,dtype=torch.complex64)
            edits,scores,_=net(y,a,b)
            alone,score,_=net(y[:1],a[:1],b[:1])
            torch.testing.assert_close(alone,edits[:1],atol=1.e-5,rtol=1.e-4)
            torch.testing.assert_close(score,scores[:1],atol=1.e-5,rtol=1.e-4)
            for k in range(3):
                self.assertLess(float((m.rms(edits[:,k])/m.rms(a)).max()),.02501)
                self.assertLess(float((edits[:,k]*a.conj()).mean(1).abs().max()),1.e-5)

    def test_reject_and_rank(self):
        scores=torch.zeros(3,6)
        scores[1,1]=1.
        scores[2,2]=.2
        scores[2,5]=10.
        self.assertEqual(m.select("FPE14",scores).tolist(),[0,2,0])
        for k,v in (("FPE12",1),("FPE13",2),("FPE15",3)):
            self.assertTrue((m.select(k,scores)==v).all())
        anchor=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
        candidates=anchor[:,None].repeat(1,3,1)
        candidates[1,0]=anchor[0]
        candidates[2,0]=anchor[1]
        self.assertEqual(r.event_labels(anchor,candidates,torch.zeros(3,dtype=torch.long)).tolist(),[0,1,2])

    def test_same_channel_and_isolation(self):
        clean=torch.randn(5,1,6,2,160).repeat(2,1,1,1,1)
        initial=clean+.1*torch.randn_like(clean)
        self.assertEqual(float(r.same_channel(initial,initial,clean)),0.)
        self.assertLess(float(r.same_channel(initial,clean.expand(-1,3,-1,-1,-1),clean)),0.)
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                v=r.metadata(side,key)
                self.assertEqual(v["updates"],2280 if key==m.first(key) else 0)
                self.assertTrue(all('/'+side+'/' in p for p in v["sources"]))
                self.assertFalse(v["U_label_reads"] or v["f_updated"] or v["target_reads"])
        for args in [('train','lora','FPE1'),('score','lora','FPE0'),('predict','joint','FPE0')]:
            with self.assertRaises(ValueError):
                r.run(*args)
