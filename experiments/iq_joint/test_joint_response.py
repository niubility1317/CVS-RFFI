import unittest
import torch
import joint_response_run as run
from predict import modes
m=run.m


class JointTest(unittest.TestCase):
    def test_natural_control_and_measured_axes(self):
        y=torch.randn(4,256,dtype=torch.complex64)
        z=torch.randn_like(y)
        atoms=m.local.nd.transplant(y,z)[0][:,m.local.BASIS:]-z[:,None]
        scores=torch.rand(5,4,17,4,2)
        scores[:,2:,...,0]=-1.
        x,w,ref=m.design(torch.randn(4,2048),atoms,scores,scores)
        self.assertEqual(x.shape,(4,m.FEATURES))
        self.assertEqual(w.shape,(4,31,17))
        self.assertTrue(torch.equal(ref[2:],torch.zeros(2,dtype=torch.long)))
        self.assertTrue(w[2:,1:].abs().sum(2).gt(0).any(1).all())
        torch.testing.assert_close(w[:,m.TIME]+w[:,m.FREQ],w)
        actual=m.render(z,atoms,w)
        reference=m.local.choose("SIR1",z,atoms,scores)[0]
        torch.testing.assert_close(actual[torch.arange(4),ref],reference)
        self.assertTrue(torch.equal(actual[:,0],z))

    def test_direct_and_marginal_disagree(self):
        scores=torch.zeros(5,2,m.N,2)
        ref=torch.tensor([m.CONTROL,0])
        time=m.TIME[m.CONTROL]
        freq=m.FREQ[m.CONTROL]
        scores[:,0,time,0]=.5
        scores[:,0,freq,0]=.3
        scores[:,0,m.CONTROL,0]=-.7
        self.assertEqual(m.decision("add",scores,ref)[0].argmax(),m.CONTROL)
        self.assertEqual(m.decision("joint",scores,ref)[0].argmax(),time)
        self.assertEqual(m.decision("freq",scores,ref)[0].argmax(),freq)
        self.assertTrue(torch.equal(m.decision("relative",scores,ref).argmax(1),ref))
        for rule in m.RULES:
            v=m.decision(rule,scores,ref)
            torch.testing.assert_close(v.sum(1),torch.ones(2))
            self.assertEqual(v[1,0],1.)

    def test_source_pairs_and_ablation(self):
        ids=torch.arange(600).repeat_interleave(25)
        code=torch.arange(25).repeat(600)
        rx=ids//120
        scene=torch.tensor([0,3,1,4,2,5,0,3,1,4,2,5,2,2,5,5,5,5,0,3,1,4,2,5,-1])[code]
        data=torch.stack([ids+60000,rx,code,scene],1)
        torch.testing.assert_close(run.paired_order(data,torch.Generator()).flatten().sort().values,
                                   torch.arange(15000))
        run.coverage("wisig",data)
        bad=data.clone()
        bad[0]=bad[1]
        with self.assertRaises(ValueError):
            run.coverage("wisig",bad)
        bad=data.clone()
        bad[0,3]=5
        with self.assertRaises(ValueError):
            run.paired_order(bad,torch.Generator())
        batch=run.paired_order(data,torch.Generator())[0]
        r=rx[batch]
        obs=torch.randn(100,m.N,9)
        obs[:,:,0]=(obs[:,:,0]>0).float()
        stable=obs[:,:,:2].clone()
        ref=torch.zeros(100,dtype=torch.long)
        net=m.Surface()
        x=torch.randn(100,m.FEATURES)
        for i in range(4):
            out=net(x)
            loss=m.objective(out,obs,stable,ref,r,m.config(m.ARMS[8*i]))[0]
            grad,dnoise=torch.autograd.grad(loss,out)
            self.assertTrue(grad.isfinite().all())
            self.assertFalse(grad[r,torch.arange(100)].any())
            self.assertEqual(bool(dnoise.any()),i==3)
            self.assertFalse(dnoise[r,torch.arange(100)].any())
            self.assertEqual(bool(grad[...,5:7].any()),i>0)
            self.assertEqual(bool(grad[...,7:].any()),i>=2)

    def test_side_and_group(self):
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                meta=run.metadata(side,key)
                self.assertTrue(all("/"+side+"/" in p for p in meta["sources"]))
                self.assertEqual(meta["updates"],2400 if key==m.first(key) else 0)
        for args in (("train","wisig","JFR1"),("predict","both","JFR0"),
                     ("score","lora","JFR0"),("train","wisig","SIR0")):
            with self.assertRaises(ValueError):
                run.run(*args)
