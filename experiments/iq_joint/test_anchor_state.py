import unittest
import torch
from torch.nn import functional as F
import anchor_state_run as r
from predict import modes

m=r.m


class StatusTests(unittest.TestCase):
    def test_conditioning_and_prior(self):
        obs=torch.zeros(5,m.N,9)
        ref=torch.arange(5)%2*15
        rx=torch.arange(5)
        obs[0,0,0]=1.
        torch.testing.assert_close(m.prior_rate(obs,ref,rx),torch.tensor([0.,.25,.25,.25,.25]))
        rates=torch.tensor([.2,.6]).logit()+torch.tensor(m.BOOST).log()
        p=torch.tensor([.0,.25,1.])
        torch.testing.assert_close(m.advantage(p,rates),torch.tensor([.2,0.,-.6]))

    def test_edit_and_fallback(self):
        ref=torch.tensor([0,15,0,15])
        q=torch.zeros(5,len(ref),m.N,4)
        for rule in m.RULES:
            self.assertTrue(torch.equal(m.select(q,ref,rule),ref))
        ix=m.prior.TIME[0]
        q[:,:,ix,1]=-.1
        q[:,:,ix,3]=.3
        q[:,:,31,3]=.9
        self.assertTrue(torch.equal(m.select(q,ref,"support_time"),ref))
        self.assertTrue(torch.equal(m.select(q,ref,"constant_time"),ref))
        self.assertTrue((m.select(q,ref,"status_matched")==31).all())
        self.assertTrue((m.select(q,ref,"status_time")==ix).all())

    def test_new_head_and_held_gradients(self):
        n=148
        ref=torch.randint(0,2,(n,))*15
        rx=torch.arange(n)%5
        rx[72:144]=rx[:72].clone()
        x=torch.randn(n,m.prior.joint.FEATURES)
        obs=torch.randn(n,m.N,9)
        truth=torch.randint(0,6,(n,))
        truth[72:144]=truth[:72].clone()
        pred=torch.randint(0,6,(n,m.N))
        obs[:,:,0]=(truth[:,None]==pred).float()
        clean=F.one_hot(truth,6).float()
        weights=m.prior.class_weights(clean,rx)
        for key in m.ARMS[::8]:
            cfg=m.config(key)
            net=m.StatusNet()
            opt=torch.optim.AdamW(net.parameters())
            out=net(x,ref)
            out[1].retain_grad()
            out[2].retain_grad()
            loss,metrics=m.objective(out,obs,obs[:,:,:2].clone(),ref,rx,clean,
                                     F.one_hot(pred,6).float(),weights,cfg)
            loss.backward()
            self.assertFalse(out[1].grad[rx,torch.arange(n)].any())
            grad=out[2].grad
            self.assertFalse(grad[rx,torch.arange(n)].any())
            self.assertFalse(grad[:,torch.arange(n),ref].any())
            hit=obs[torch.arange(n),ref,0].bool()
            self.assertFalse(grad[:,hit,:,0].any())
            self.assertFalse(grad[:,~hit,:,1].any())
            self.assertTrue(grad.abs().sum()>0)
            self.assertEqual(len(metrics),len(r.FIELDS))
            self.assertTrue(metrics.isfinite().all())
            r.clip_folds(net)
            opt.step()

    def test_source_contract(self):
        for i,key in enumerate(m.ARMS):
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                d=r.metadata(side,key)
                self.assertEqual(d["anchor_features"],bool(i//8%2))
                self.assertEqual(d["anchor_pairs"],i>=16)
                self.assertTrue(d["bank"].endswith(r.old.RUN+"/"+side))
                self.assertFalse(d["target_reads"] or d["U_label_reads"] or d["f_updated"])
        for args in (("train","both","AST0"),("train","wisig","AST1"),
                     ("score","lora","AST8"),("predict","wisig","TWP0")):
            with self.assertRaises(ValueError):r.run(*args)
