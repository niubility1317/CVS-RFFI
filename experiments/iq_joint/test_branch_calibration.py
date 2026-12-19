import unittest
import torch
from types import SimpleNamespace
import branch_calibration as m
import branch_calibration_run as r
from predict import modes


class CalibrationTests(unittest.TestCase):
    def test_independence_and_scale(self):
        x=torch.randn(5,13,43,5)
        ref=torch.randint(0,2,(13,))*15
        transformed=x*torch.tensor([3.,3.,.125,11.,11.])
        for rule in m.RULES:
            idx=m.select(x,ref,rule)
            self.assertEqual(int(idx[0]),int(m.select(x[:,:1],ref[:1],rule)[0]))
            if not rule.startswith("replay"):
                self.assertTrue(torch.equal(idx,m.select(transformed,ref,rule)))
            self.assertTrue(torch.equal(ref,m.select(torch.zeros_like(x),ref,rule)))

    def test_conflict_and_return(self):
        x=torch.zeros(5,2,43,5)
        ref=torch.tensor([0,15])
        pos=m.pdv.prior.TIME[0]
        alt=m.pdv.prior.TIME[1]
        x[:,:,pos,3:]=.8
        x[:,:,pos,2]=-.4
        x[:,:,alt,2]=1.
        self.assertTrue(torch.equal(m.select(x,ref,"agreement"),ref))
        self.assertTrue((m.select(x,ref,"replay_risk")==pos).all())
        self.assertTrue((m.select(x,ref,"relative")==alt).all())
        x[:,:,alt,2]=0.
        x[:,:,pos,2]=.001
        self.assertTrue((m.select(x,ref,"agreement")==pos).all())

    def test_crossed_policy(self):
        x=torch.randn(5,8,43,5)
        ref=torch.arange(8)%2*15
        for rule,a,b in [('replay_base',0,4),('replay_risk',3,1)]:
            original=torch.zeros_like(x)
            original[...,0]=x[...,a]
            original[...,2]=x[...,b]
            torch.testing.assert_close(m.select(x,ref,rule),m.pdv.select(original,ref,'base_fixed'))

    def test_contract_and_frozen_state(self):
        def model():
            return SimpleNamespace(parent=torch.nn.Linear(1,2),natural=torch.nn.Identity(),
                                   hard=torch.nn.Identity(),head=SimpleNamespace(constant=torch.zeros(5)))
        a,b=model(),model()
        with self.assertRaises(ValueError):
            r.shared(a,b)
        b.parent.load_state_dict(a.parent.state_dict())
        b.head.constant[1]=.1
        with self.assertRaises(ValueError):
            r.shared(a,b)
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for s in ('wisig','lora'):
                d=r.metadata(s,key)
                self.assertFalse(d["updates"] or d["steps"] or d["target_reads"] or d["f_updated"])
                self.assertTrue(all('/'+s+'/' in path for path in d['sources']))
        for args in [('bind','lora','BCL3'),('train','wisig','BCL0'),
                     ('predict','both','BCL0'),('score','lora','BCL8')]:
            with self.assertRaises(ValueError):
                r.run(*args)
