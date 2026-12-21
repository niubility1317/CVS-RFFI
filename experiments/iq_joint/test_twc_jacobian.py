import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_jacobian as q
import twc_jacobian_run as r
from sfx5_mobile import size


class TestSensitivity(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(701)

    def test_positions(self):
        scene = torch.arange(6).repeat_interleave(torch.tensor([2,2,4,2,2,6]))
        scene = scene[torch.rand(150,18).argsort(1)]
        ix = torch.arange(150*18)
        data = {"ids":torch.stack((ix//18,ix,ix,scene.flatten()),1),
                "raw":[(torch.stack((ix,-ix)),None)],"x":torch.arange(150)}
        for shard in (0,3,7):
            selected = r.bank.r.select_packets(data,shard)[0][:900]
            ids = torch.cat((q.complement(scene,shard).flatten(),selected))
            self.assertTrue(torch.equal(ids.sort().values,ix))
        with self.assertRaises(ValueError):
            q.complement(scene.zero_(),1)

    def test_gradients(self):
        x = torch.randn(52,256,dtype=torch.complex64)
        def fake(reader,y,side):
            return torch.stack([y[:,0].real,y[:,1].real,y[:,2].imag],1),y.real
        with patch.object(q.b,"forward",side_effect=fake):
            g,gap = q.sensitivity(None,lambda z:z,"lora",x)
        self.assertFalse(g.requires_grad)
        torch.testing.assert_close(g.norm(dim=2),torch.ones_like(gap))
        self.assertTrue((gap>=0).all())
        aux = nn.Linear(64,128)
        for key in ("JWC3","JWC7","JWC11"):
            model = q.student(key)
            a,b = q.groups(model)
            z,p = model.observe(x)
            data = dict(y=x,initial=z,logit=p,observation=x,final=x*.93,z=x*.8,
                        g=g,gap=gap,edits=torch.randn(52,2,256,dtype=x.dtype)*.01,
                        features=torch.randn(52,16,128))
            def grad(k):
                loss,log = q.objective(model,k,aux,data,.7)
                self.assertEqual(log.numel()+1,len(q.NAMES))
                return torch.autograd.grad(loss,model.proj.weight)[0]
            without = q.KEYS[q.KEYS.index(key)-2]
            self.assertGreater(float((grad(key)-grad(without)).norm()),1.e-6)
            self.assertLess(size(model)["real_scalars"],1000000)

    def test_balanced_and_fail_closed(self):
        from predict import modes
        for j in range(16):
            slots = [r.channel_set(18,t,j) for t in range(6)]
            self.assertEqual(sorted(slots),[j,j,j+16,j+16,j+32,j+32])
            self.assertTrue(all(r.channel_set(6,t,j)==j for t in range(6)))
        jobs = r.tasks()
        self.assertEqual(len(jobs),172)
        seen = set()
        for name,mode,args,deps,files in jobs:
            self.assertTrue(set(deps)<=seen)
            seen.add(name)
            k = args[-1]
            if mode=="score" and k!="pairs":
                self.assertEqual(modes(k),["raw","restored"])
                self.assertIn("-predict-",deps[0])
        info = dict(**r.signature("lora","JWC1"),**size(q.student("JWC1")))
        r.validate("lora","JWC1",info)
        for diff in (dict(side="wisig"),dict(parent_key="PWC6"),dict(parent="other"),
                     dict(U_label_reads=1),dict(target_reads=1),dict(real_scalars=1000001)):
            with self.assertRaises(ValueError):
                r.validate("lora","JWC1",dict(info,**diff))
