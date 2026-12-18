import unittest
import torch
from torch.nn import functional as F
import twin_policy as m
import twin_policy_run as run
from predict import modes


class PolicyTests(unittest.TestCase):
    def test_random_streams(self):
        original={run.DRAW+i+1 for i in range(run.SHARDS)}
        new={run.REDRAW+i for i in range(run.SHARDS)}
        self.assertEqual(len(original|new),2*run.SHARDS)

    def test_pair_order(self):
        ids=torch.arange(600).repeat_interleave(37)
        code=torch.arange(37).repeat(600)
        info=torch.stack((ids+6000,ids//120,code,(code%18)%6),1)
        idx=run.order(info,torch.Generator().manual_seed(318))
        self.assertEqual(idx.shape,(150,148))
        self.assertTrue(torch.equal(idx.flatten().sort().values,torch.arange(len(ids))))
        self.assertTrue(torch.equal(info[idx[:,:72]]+torch.tensor([0,0,18,0]),info[idx[:,72:144]]))
        self.assertTrue((code[idx[:,144:]]==36).all())
        info[18,3]+=1
        with self.assertRaises(ValueError):
            run.order(info,torch.Generator())

    def test_opposite_twin_signals(self):
        delta=torch.zeros(148,m.N)
        delta[2,7]=-1.
        delta[74,7]=1.
        delta[144,6]=1.
        common,diff=m.targets(delta,True)
        torch.testing.assert_close(common[2,7],torch.tensor([.5,.5]))
        torch.testing.assert_close(diff[2,7],torch.tensor([0.,1.]))
        self.assertFalse(diff[144:].any())
        self.assertFalse(m.targets(delta,False)[1].any())
        torch.testing.assert_close((common+diff)[:,:,0]-(common+diff)[:,:,1],delta)
        self.assertTrue(torch.equal(common[:72],common[72:144]))

    def test_false_alarm_and_fold_isolation(self):
        refs=torch.zeros(5,dtype=torch.long)
        rx=torch.arange(5)
        clean=F.one_hot((rx>0).long(),3).float()
        weights=m.class_weights(clean,rx)
        changed=clean.clone()
        changed[0]=clean[1]
        torch.testing.assert_close(m.class_weights(changed,rx)[0],weights[0])
        proposals=clean[:,None].repeat(1,m.N,1)
        proposals[0,0]=torch.tensor([0.,1.,0.])
        proposals[0,1]=torch.tensor([0.,0.,1.])
        hit=(proposals*clean[:,None]).sum(2)
        scores=torch.zeros(5,5,m.N)
        scores[:,:,1]=1.
        active=(rx[:,None]!=rx[None]).float()
        val,cost=m.policy_risk(scores,hit,refs,active,clean,proposals,weights,True)
        self.assertFalse(val.any())
        self.assertEqual(cost[0],0.)
        self.assertTrue((cost[1:]>0).all())
        self.assertFalse(m.policy_risk(scores,hit,refs,active,clean,proposals,weights,False)[1].any())

    def test_fold_gradient(self):
        ref=torch.zeros(148,dtype=torch.long)
        rx=torch.arange(148)%5
        rx[72:144]=rx[:72].clone()
        obs=torch.randn(148,m.N,9)
        labels=torch.arange(148)%6
        labels[72:144]=labels[:72].clone()
        pred=torch.randint(0,6,(148,m.N))
        obs[:,:,0]=(pred==labels[:,None]).float()
        clean=F.one_hot(labels,6).float()
        net=m.TwinSurface()
        x=torch.randn(148,m.joint.FEATURES)
        for k in m.ARMS[::8]:
            net.zero_grad()
            o=net(x)
            for q in o:q.retain_grad()
            loss,stats=m.objective(o,obs,obs[:,:,:2].clone(),ref,rx,clean,
                           F.one_hot(pred,6).float(),m.class_weights(clean,rx),m.config(k))
            loss.backward()
            self.assertTrue(stats.isfinite().all())
            run.clip_folds(net)
            for q in o:self.assertFalse(q.grad[rx,torch.arange(148)].any())

    def test_matched_candidates_and_abstention(self):
        atoms=torch.randn(4,17,256,dtype=torch.complex64)
        w=torch.randn(4,31,17)
        w[:,0]=0
        weights=m.expand(w,atoms)
        length=torch.bmm(weights.to(atoms.dtype),atoms).norm(dim=2)
        for j in (31,37):
            torch.testing.assert_close(length[:,m.TIME],length[:,j:j+6])
        ref=torch.tensor([0,15,0,15])
        scores=torch.zeros(5,4,m.N,3)
        for rule in m.RULES:self.assertTrue(torch.equal(m.select(scores,ref,rule),ref))
        scores[:,:,m.TIME[2],0]=.3
        scores[:,:,33,0]=.8
        scores[:,:,34,0]=.9
        self.assertTrue((m.select(scores,ref,"blend_direction")==33).all())
        self.assertTrue((m.select(scores,ref,"blend_matched")==34).all())
        self.assertTrue((m.select(scores,ref,"blend_time")==m.TIME[2]).all())

    def test_permissions(self):
        for i,key in enumerate(m.ARMS):
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                s=run.metadata(side,key)
                self.assertTrue(all("/"+side+"/" in p for p in s["sources"]))
                self.assertEqual(s["updates"],2400 if i%8==0 else 0)
                self.assertEqual(s["protect"],bool(i//8%2))
                self.assertEqual(s["twins"],i>=16)
        for args in (("train","wisig","TWP2"),("score","lora","TWP0"),
                     ("train","both","TWP0"),("train","wisig","GPR0")):
            with self.assertRaises(ValueError):run.run(*args)
