import unittest
import torch
from torch.nn import functional as F
import noise_rotation_run as r
from predict import modes

m=r.m


class RotationTests(unittest.TestCase):
    def test_fixed_packets_and_balanced_pairs(self):
        ids=torch.arange(600).repeat_interleave(37)
        code=torch.arange(37).repeat(600)
        k=code%18
        scene=torch.where(k<12,(k//2)%3+3*(k%2),torch.where(k<14,2,5))
        scene[code==36]=-1
        left=torch.stack((ids,ids//120,code,scene),1)
        info=torch.cat((left,left+torch.tensor([600,0,0,0])))
        ids=r.selected(info)
        extra=torch.arange(64800).reshape(-1,6)+len(info)
        table=torch.cat((ids,extra),1)
        ext=torch.cat((info,info[ids[:,0]].repeat_interleave(6,0)))
        allowed=info[ids[:,0],3]%3==2
        for full in (False,True):
            gen=torch.Generator().manual_seed(7)
            choices=[]
            for e in range(4):
                ix,c=r.epoch_rows(info,table,allowed|full,gen,e)
                twins=ix[:,:144].view(-1,2,72)
                self.assertTrue((twins[:,0]!=twins[:,1]).all())
                a=ext[twins[:,0]]
                b=ext[twins[:,1]]
                torch.testing.assert_close(a[:,:,[0,1,3]],b[:,:,[0,1,3]])
                self.assertTrue(torch.equal(a[:,:,2]%18,b[:,:,2]%18))
                self.assertTrue((ext[ix[:,144:],2]==36).all())
                self.assertTrue((torch.bincount(a[:,:,0].flatten())==9).all())
                self.assertTrue(torch.equal(c.flatten().sort().values,torch.arange(10800)))
                choices.append(twins.flatten())
            actual=torch.cat(choices)
            self.assertEqual(actual.unique().numel(),86400 if full else 57600)
            if not full:
                self.assertFalse(torch.isin(actual,table[~allowed,2:].flatten()).any())

    def test_teacher_respects_observed_draws(self):
        hits=torch.tensor([[[1.,0.],[0.,1.],[1.,0.],[0.,1.]]]).expand(2,-1,-1).clone()
        ctrl=torch.tensor([[0,1,1,0]]).expand(2,-1)
        share=r.shared_target(hits,ctrl,torch.tensor([True,False]))
        torch.testing.assert_close(share[0],torch.full((2,2),.25))
        torch.testing.assert_close(share[1],torch.tensor([[0.,.5],[0.,.5]]))
        delta=torch.tensor([[1.,-1.],[0.,1.]])
        both,diff=m.prior.targets(delta,True,share)
        torch.testing.assert_close(both[...,0]-both[...,1]+2.*(diff[...,0]-diff[...,1]),delta)

    def test_minority_reversal(self):
        delta=torch.tensor([[1.,-1.]])
        pop=torch.tensor([[[.125,.875],[.875,.125]]])
        shared,diff=m.prior.targets(delta,True,pop)
        self.assertTrue((diff.sum(-1)<=1.).all())
        torch.testing.assert_close(diff.sum(-1),torch.full_like(delta,.875))
        torch.testing.assert_close(shared[...,0]-shared[...,1]+2.*(diff[...,0]-diff[...,1]),delta)
        ref=torch.tensor([0,15])
        net=m.StatusNet()
        out=net(torch.randn(2,m.prior.joint.FEATURES),ref)
        plain=m.scores(out,ref)
        full=m.scores(out,ref,population=True)
        torch.testing.assert_close(full[...,5],2.*plain[...,5])
        torch.testing.assert_close(full[...,1],.5*(full[...,0]+full[...,4]+full[...,5]))
        torch.testing.assert_close(full[...,1],plain[...,1]+.5*plain[...,5])

    def test_independent_realization(self):
        signal=torch.randn(5,256,dtype=torch.complex64)
        scale=torch.rand(5,1)
        def make(j):
            return r.redraw(signal,scale,torch.Generator().manual_seed(r.DRAW+j))
        self.assertFalse(torch.equal(make(0),make(r.EXTRA)))
        torch.testing.assert_close(make(1),make(1))
        torch.testing.assert_close(r.redraw(signal,scale*0,torch.Generator()),signal)

    def test_parent_rules(self):
        x=torch.randn(12,m.prior.joint.FEATURES)
        ref=torch.randint(0,2,(len(x),))*15
        outputs=m.StatusNet()(x,ref)
        q=m.scores(outputs,ref)
        old=m.base.scores(outputs,ref)
        for rule in m.RULES[:5]:
            self.assertTrue(torch.equal(m.select(q,ref,rule),m.base.select(old,ref,rule)))
        for rule in m.RULES:
            self.assertTrue(torch.equal(m.select(torch.zeros_like(q),ref,rule),ref))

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
            out[0][0].retain_grad()
            out[1].retain_grad()
            out[2].retain_grad()
            pop=torch.zeros(n,m.N,2) if cfg["population"] else None
            loss,metrics=m.anchor.objective(out,obs,obs[:,:,:2].clone(),ref,rx,clean,
                                     F.one_hot(pred,6).float(),weights,cfg,population=pop)
            loss.backward()
            self.assertFalse(out[1].grad[rx,torch.arange(n)].any())
            self.assertFalse(out[0][0].grad[rx,torch.arange(n)].any())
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
                self.assertEqual(d["all_scenes"],bool(i//8%2))
                self.assertEqual(d["population"],i>=16)
                self.assertTrue(d["bank"].endswith(r.old.RUN+"/"+side))
                self.assertFalse(d["target_reads"] or d["U_label_reads"] or d["f_updated"])
        for args in (("train","both","NRW0"),("train","wisig","NRW1"),
                     ("score","lora","NRW8"),("predict","wisig","TWP0")):
            with self.assertRaises(ValueError):r.run(*args)
