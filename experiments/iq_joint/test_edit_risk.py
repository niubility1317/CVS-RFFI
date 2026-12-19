import unittest
import torch
import edit_risk as m
import edit_risk_run as r
from predict import modes


class EditTests(unittest.TestCase):
    def test_gain_removal_and_sign(self):
        a,d=torch.randn(2,10,256,dtype=torch.complex64)
        bank=m.directions(a,d)
        self.assertTrue(torch.equal(bank[:,::2],-bank[:,1::2]))
        torch.testing.assert_close(bank[:,2],bank[:,4]+bank[:,6])
        corr=(bank[:,2]*a.conj()).reshape(len(a),16,16).mean(2)
        self.assertLess(float(corr.abs().max()),1.e-5)
        aligned=m.directions(a,a*(.1+.2j))
        self.assertLess(float(aligned[:,2].abs().max()),1.e-5)

    def test_keep_uncertain_and_unprofitable(self):
        a,d=torch.randn(2,4,256,dtype=torch.complex64)
        scores=torch.zeros(5,4,8,2)
        edits=m.directions(a,d)
        for key in m.ARMS:
            self.assertTrue(torch.equal(m.choose(key,a,edits,scores)[0],a))
        scores[0,:,0,0]=1.
        self.assertTrue(torch.equal(m.choose("EDR0",a,edits,scores)[0],a+d))
        self.assertTrue(torch.equal(m.choose("EDR1",a,edits,scores)[0],a))
        scores[:,:,:,0]=-.1
        scores[:,:,0,0]=.2
        self.assertTrue(torch.equal(m.choose("EDR3",a,edits,scores)[0],a))

    def test_interventions(self):
        labels=torch.tensor([[1.,0.],[1.,0.]])
        logits=labels[:,None,:].repeat(1,9,1)
        logits[1,0]=torch.tensor([0.,1.])
        logits[0,1]=torch.tensor([0.,1.])
        clean=torch.randn(2,6,2,160)
        acts=clean[:,None].repeat(1,9,1,1,1)
        out=r.targets(logits,acts,labels,clean)
        self.assertEqual(out[:,0,0].tolist(),[2.,1.])
        self.assertTrue(out[0,0,2]>0 and out[1,0,2]==0)
        self.assertEqual(out.shape,(2,8,5))
        self.assertLess(float(out[:,:,3:].abs().max()),.0001)

    def test_fold_and_pair_isolation(self):
        groups=[torch.arange(10800),torch.arange(10800,21600),torch.arange(21600,22800)]
        idx=r.batches(groups,torch.Generator().manual_seed(22))
        self.assertEqual(idx.unique().numel(),22800)
        self.assertTrue(torch.equal(idx[:,:72]+10800,idx[:,72:144]))
        net=m.Risk()
        x=torch.randn(10,m.FEATURES)
        target=torch.zeros(10,8,5)
        loss,_=r.objective(net(x),target,torch.zeros(10,16),torch.zeros(10,dtype=torch.long),
                           target,m.config("EDR14"))
        loss.backward()
        self.assertTrue(all(float(p.grad[0].abs().max())==0 for p in net.parameters()))
        self.assertGreater(float(net.head.bias.grad[1].abs().max()),0.)

    def test_side_and_schedule(self):
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                meta=r.metadata(side,key)
                self.assertEqual(meta["updates"],2400 if key==m.first(key) else 0)
                self.assertTrue(all('/'+side+'/' in path for path in meta["sources"]))
                self.assertFalse(meta["f_updated"] or meta["U_label_reads"] or meta["target_reads"])
        for args in [('train','wisig','EDR1'),('predict','both','EDR0'),('score','lora','EDR0')]:
            with self.assertRaises(ValueError):
                r.run(*args)
