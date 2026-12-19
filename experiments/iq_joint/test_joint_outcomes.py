import unittest
import torch
import joint_outcomes as m
import joint_outcomes_run as r
from margin_transfer import STATE,LOCAL


class OutcomeTests(unittest.TestCase):
    def test_joint_support_and_comparison(self):
        bits,both,wins=m.support()
        self.assertEqual(bits.unique(dim=0).size(0),63)
        self.assertEqual(both.shape,(63,15))
        p=wins.view(127,7,7)
        self.assertEqual(p.unique(dim=0).size(0),127)
        for idx in range(1,64):
            torch.testing.assert_close(p[idx],p[idx+63].T)
        self.assertTrue(torch.equal(p[1,1],torch.tensor([1.,0.,1.,1.,1.,1.,1.])))
        self.assertEqual(p[-1,0].sum(),6)
        self.assertEqual(p[0].sum(),0)
        self.assertTrue((p*p.transpose(1,2)==0).all())
        with self.assertRaises(ValueError):
            m.config("RWR0")

    def test_noise_reversal_and_excluded_receiver(self):
        event=torch.tensor([[1,0,0,0,0,0],[2,0,0,0,0,0]])
        mask=torch.ones(1,2,dtype=torch.bool)
        wins=m.support()[2].view(-1,7,7)[[1,64]][None]*.8+.01
        good=r.reversal_loss(wins,event,mask,1)
        wrong=r.reversal_loss(wins.flip(1),event,mask,1)
        self.assertLess(good,wrong)
        self.assertLess(r.preference_loss(wins,event,mask),r.preference_loss(wins.flip(1),event,mask))
        mask[0,1]=False
        self.assertEqual(r.reversal_loss(wins,event,mask,1),0.)
        self.assertEqual(r.reversal_loss(wins,event*0,~mask,1),0.)

    def test_single_packet_and_no_held_gradient(self):
        torch.manual_seed(276)
        model=m.Response()
        x=torch.randn(10,STATE)
        d=torch.randn(10,6,LOCAL)
        out=model(x,d)
        cfg=m.config("JOC15")
        scores=m.prediction(out,cfg)
        torch.testing.assert_close(scores[:,:1],m.prediction(model(x[:1],d[:1]),cfg))
        self.assertTrue(((out[-1]+out[-1].transpose(-1,-2))<=1.00001).all())
        t=torch.zeros(10,6,4)
        t[0,0,0]=1
        t[4,0,0]=2
        t[2,:,0]=2
        loss,stat=r.objective(out,t,torch.ones(10,16),torch.zeros(10,dtype=torch.long),cfg,pairs=4)
        self.assertTrue(stat.isfinite().all())
        loss.backward()
        self.assertTrue(all((p.grad[0]==0).all() for p in model.parameters()))
        self.assertGreater(model.up.weight.grad[1:].norm(),0.)
        self.assertTrue(torch.isfinite(r.clip_folds(model)).all())

    def test_raw_detail_and_veto(self):
        scores=torch.zeros(5,2,6,4)
        scores[...,2]=1.
        scores[:,:,0,0]=.4
        scores[:,:,3,0]=.5
        self.assertEqual(m.select("JOC12",scores).tolist(),[1,1])
        self.assertEqual(m.select("JOC13",scores).tolist(),[4,4])
        scores[0,0,:,0]=-.01
        self.assertEqual(m.select("JOC15",scores).tolist(),[0,4])
        scores[...,3]=1.
        self.assertEqual(m.select("JOC14",scores).tolist(),[0,0])
