import unittest
import torch
from torch.nn import functional as F
import packet_diversity_run as r
from predict import modes

m=r.m


class DiversityTests(unittest.TestCase):
    def test_twin_budget_and_coverage(self):
        ids=torch.arange(600).repeat_interleave(37)
        code=torch.arange(37).repeat(600)
        k=code%18
        scene=torch.where(k<12,(k//2)%3+3*(k%2),torch.where(k<14,2,5))
        scene[code==36]=-1
        left=torch.stack((ids,ids//120,code,scene),1)
        info=torch.cat((left,left+torch.tensor([600,0,0,0])))
        for rotate in (False,True):
            used=[]
            for epoch in (0,1):
                g=torch.Generator().manual_seed(epoch+123)
                table=r.epoch_rows(info,g,epoch,rotate)
                q=info[table]
                self.assertEqual(q.shape,(150,148,4))
                torch.testing.assert_close(q[:,:72]+torch.tensor([0,0,18,0]),q[:,72:144])
                self.assertTrue((q[:,144:,2]==36).all())
                views=q[:,:144].flatten(0,1)
                scene_freq=torch.bincount(views[:,0]*6+views[:,3]).reshape(1200,6)
                self.assertTrue((scene_freq==torch.tensor([2,2,4,2,2,6])).all())
                used.append(table[:,:144].flatten())
            self.assertEqual(torch.cat(used).unique().numel(),43200 if rotate else 21600)
        broken=info.clone()
        broken[0,2]=1
        with self.assertRaises(ValueError):
            r.epoch_rows(broken,torch.Generator(),0,True)

    def test_direction_and_isolation(self):
        x=torch.randn(5,11,43,4)
        ref=torch.arange(11)%2*15
        d=m.relative(x,ref)
        self.assertFalse(d[:,torch.arange(len(ref)),ref].any())
        torch.testing.assert_close(d,m.relative(5.*x+.2,ref))
        torch.testing.assert_close(d[:,:1],m.relative(x[:,:1],ref[:1]))
        torch.testing.assert_close(d.square().sum(2),torch.ones_like(d[:,:,0]))

    def test_limited_proposals(self):
        ref=torch.tensor([0,15,0,15])
        q=torch.zeros(5,len(ref),m.N,5)
        q[...,4]=10.
        for rule in m.RULES:
            self.assertTrue(torch.equal(m.select(q,ref,rule),ref))
        q[:,:,31,2]=1.
        q[:,:,m.prior.TIME[0],2]=.1
        self.assertTrue((m.select(q,ref,"fixed_matched")==31).all())
        self.assertTrue((m.select(q,ref,"rank_fixed")==m.prior.TIME[0]).all())
        self.assertTrue(torch.equal(m.select(q,ref,"status_time"),ref))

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
            loss,metrics=m.objective(out,obs,obs[:,:,:2].clone(),ref,rx,clean,
                                     F.one_hot(pred,6).float(),weights,cfg)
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
                self.assertEqual(d["rotate"],bool(i//8%2))
                self.assertEqual(d["alignment"],i>=16)
                self.assertTrue(d["bank"].endswith(r.old.RUN+"/"+side))
                self.assertFalse(d["target_reads"] or d["U_label_reads"] or d["f_updated"])
        for args in (("train","both","PDV0"),("train","wisig","PDV1"),
                     ("score","lora","PDV8"),("predict","wisig","TWP0")):
            with self.assertRaises(ValueError):r.run(*args)
