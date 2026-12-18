import unittest
import torch
from torch.nn import functional as F
import switch_cost_run as r
from predict import modes

m=r.m


class SwitchTests(unittest.TestCase):
    def test_relative_waveform_and_isolation(self):
        y=torch.randn(4,256,dtype=torch.complex64)
        z=torch.randn_like(y)
        atoms=torch.randn(4,17,256,dtype=y.dtype)
        w=torch.randn(4,m.N,17)
        ref=torch.tensor([15,0,15,0])
        h=m.describe(y,z,(atoms,w,ref))
        self.assertEqual(h.shape,(4,43,99))
        self.assertFalse(h[torch.arange(4),ref].any())
        torch.testing.assert_close(h[:1],m.describe(y[:1],z[:1],(atoms[:1],w[:1],ref[:1])))
        a=torch.randn(4,m.prior.joint.FEATURES)
        for use in [False,True]:
            net=m.SwitchSurface(use)
            v=net(a,h,ref)[1]
            swapped=net(a,h.flip(1),ref)[1]
            self.assertEqual(torch.equal(v,swapped),not use)

    def test_ordered_accounting(self):
        mask=torch.ones(5,3)
        mask[0,1]=0
        src=torch.tensor([0,1,0])
        dst=torch.tensor([[1],[0],[2]])
        advantage=torch.tensor([[1.],[-1.],[0.]])
        p=torch.ones(5,3,1,requires_grad=True)
        net,cost=m.directional_cost(p,advantage,src,dst,mask,3,True)
        global_cost=m.directional_cost(p,advantage,src,dst,mask,3,False)[1]
        self.assertGreater(float(cost[1]),float(global_cost[1]))
        torch.testing.assert_close(net[1],torch.tensor(-.1/3))
        torch.testing.assert_close(cost[1],torch.tensor(1.1/3))
        grad=torch.autograd.grad(cost.sum(),p)[0]
        self.assertEqual(float(grad[0,1]),0.)
        self.assertGreater(float(grad[1,1]),0.)
        self.assertGreater(float(grad[1,2]),0.)

    def test_new_head_and_held_gradients(self):
        n=148
        ref=torch.randint(0,2,(n,))*15
        rx=torch.arange(n)%5
        rx[72:144]=rx[:72].clone()
        x=torch.randn(n,m.prior.joint.FEATURES)
        desc=torch.randn(n,m.N,m.D)
        obs=torch.randn(n,m.N,9)
        truth=torch.randint(0,6,(n,))
        truth[72:144]=truth[:72].clone()
        pred=torch.randint(0,6,(n,m.N))
        obs[:,:,0]=(truth[:,None]==pred).float()
        clean=F.one_hot(truth,6).float()
        weights=m.prior.class_weights(clean,rx)
        for key in m.ARMS[::8]:
            cfg=m.config(key)
            net=m.SwitchSurface(cfg["geometry"])
            opt=torch.optim.AdamW(net.parameters())
            out=net(x,desc,ref)
            out[1].retain_grad()
            loss,metrics=m.objective(out,obs,obs[:,:,:2].clone(),ref,rx,clean,
                                     F.one_hot(pred,6).float(),weights,cfg)
            loss.backward()
            self.assertFalse(out[1].grad[rx,torch.arange(n)].any())
            self.assertTrue(metrics.isfinite().all())
            r.clip_folds(net)
            opt.step()

    def test_reference_and_relative_order(self):
        ref=torch.tensor([0,15,0,15])
        q=torch.zeros(5,len(ref),m.N,3)
        for rule in m.RULES:
            self.assertTrue(torch.equal(m.select(q,ref,rule),ref))
        idx=m.prior.TIME[0]
        q[:,:,idx,1]=.7
        q[:,:,idx,2]=-.1
        self.assertTrue(torch.equal(m.select(q,ref,"support_time"),ref))
        q[:,:,31,:]=.8
        self.assertTrue((m.select(q,ref,"combined_direction")==31).all())
        self.assertTrue((m.select(q,ref,"combined_time")==idx).all())

    def test_source_contract(self):
        for i,key in enumerate(m.ARMS):
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("wisig","lora"):
                d=r.metadata(side,key)
                self.assertEqual(d["geometry"],bool(i//8%2))
                self.assertEqual(d["directed"],i>=16)
                self.assertTrue(d["bank"].endswith(r.old.RUN+"/"+side))
                self.assertTrue(d["action_bank"].endswith(r.RUN+"/"+side))
                self.assertFalse(d["target_reads"] or d["U_label_reads"] or d["f_updated"])
        for args in (("train","both","SWC0"),("train","wisig","SWC1"),
                     ("score","lora","SWC8"),("predict","wisig","TWP0")):
            with self.assertRaises(ValueError):r.run(*args)
