import unittest
import torch
from torch.nn import functional as F
import reference_trust as m
import reference_trust_run as r
from predict import modes


class TrustTests(unittest.TestCase):
    def test_no_self_vote_and_equal_scenes(self):
        scenes=[0,1,2,3,4,5]*2+[2,2,5,5,5,5]
        group=torch.tensor([[8,0,i,s] for i,s in enumerate(scenes*2+[-1])])
        teacher=torch.randn(1,6).expand(37,-1)
        signals=10.*F.one_hot(group[:,3].clamp_min(0),6).float()
        first=r.consensus(group,teacher,signals,signals)[3]
        torch.testing.assert_close(first[-1],torch.ones(6)/6)
        changed=signals.clone()
        changed[group[:,3]==5]=torch.randn(12,6)
        second=r.consensus(group,teacher,changed,changed)[3]
        torch.testing.assert_close(first[group[:,3]==5],second[group[:,3]==5])
        self.assertFalse(torch.equal(first[0],second[0]))
        invalid=group.clone()
        invalid[invalid[:,3]==5,3]=2
        with self.assertRaises(ValueError):
            r.consensus(invalid,teacher,signals,signals)

    def test_posterior_matches_enumerating_classes(self):
        y=torch.tensor([[0,1,0,2,1,1,1],[1,2,0,0,0,1,0]])
        z=F.one_hot(y,3).float()*3
        q=torch.tensor([[.4,.3,.3],[.7,.1,.2]])
        geometry=torch.rand(2,6)
        events,status,dense=r.response_targets(z,q,geometry,True)
        for col in (events,status):
            torch.testing.assert_close(col.sum(-1),torch.ones_like(col[...,0]))
        for j in range(2):
            expected=torch.zeros(2,4)
            for label in range(3):
                prior=int(y[j,0])==label
                for sign in (0,1):
                    correct=y[j,1+sign::2]==label
                    cls=(3 if not correct.any() else 2 if not correct.all() else 0) if prior else int(correct.any())
                    expected[sign,cls]+=q[j,label]
            torch.testing.assert_close(status[j],expected)
        hard=F.one_hot(y[:,0],3).float()
        _,signed,_=r.response_targets(z,hard,geometry,True)
        self.assertEqual(signed.argmax(2).tolist(),[[3,2],[2,3]])

    def test_hard_reference_recovers_control(self):
        torch.manual_seed(12)
        x=torch.randn(20,7,6)
        h=torch.randn(20,7,160)
        teacher=torch.randn(20,6)
        original=r.old.targets(x,h,teacher,h[:,0])
        q=F.one_hot(teacher.argmax(1),6).float()
        e,s,d=r.response_targets(x,q,original[:,:,3],False)
        net=m.prev.Response()
        out=net(torch.randn(20,m.prev.STATE),torch.randn(20,6,m.prev.LOCAL))
        rx=torch.arange(20)%5
        level=torch.rand(20,16)
        actual=r.objective(out,e,s,d,level,rx,d.roll(10,0)[:,:,1],torch.ones(20),m.config("RLT0"))
        expected=r.old.objective(out,original,level,rx,original.roll(10,0),m.config("RLT0"))
        torch.testing.assert_close(actual,expected)
        scores=m.prediction(out,m.config("RLT0"))
        self.assertTrue(torch.equal(m.select("RLT2",scores),m.prev.select("MTR14",scores)))

    def test_signed_veto_and_gradient_isolation(self):
        scores=torch.zeros(5,1,6,4)
        scores[:,:,:,2]=.5
        scores[:,:,::2,3]=1.
        scores[:,:,0,0]=.8
        scores[:,:,1,0]=.4
        self.assertEqual(m.select("RLT14",scores).item(),2)
        self.assertEqual(m.select("RLT15",scores).item(),0)
        net=m.SignedResponse()
        raw=net(torch.randn(10,m.prev.STATE),torch.randn(10,6,m.prev.LOCAL))
        e,s,d=r.response_targets(torch.randn(10,7,6),torch.randn(10,6).softmax(1),torch.rand(10,6),True)
        loss,_=r.objective(raw,e,s,d,torch.rand(10,16),torch.zeros(10,dtype=torch.long),
                           d.roll(5,0)[:,:,1],torch.ones(10),m.config("RLT14"))
        loss.backward()
        self.assertTrue(all(p.grad[0].abs().max()==0 for p in net.parameters()))
        self.assertGreater(net.offset.weight.grad[1].norm().item(),0.)

    def test_protocol(self):
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                v=r.metadata(side,key)
                self.assertFalse(v["U_label_reads"] or v["target_reads"] or v["f_updated"])
                self.assertTrue(all('/'+side+'/' in p for p in v["sources"]))
                self.assertEqual(v['updates'],2400 if key==m.first(key) else 0)
        for args in [('train','lora','RLT1'),('score','lora','RLT0'),('predict','both','RLT0')]:
            with self.assertRaises(ValueError):
                r.run(*args)
