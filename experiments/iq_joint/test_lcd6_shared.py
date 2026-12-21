import unittest
import torch
import lcd6_shared as m
import lcd6_shared_run as r
from lcd6_shared_dispatch import jobs
from predict import modes


class SharedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)

    def test_source_mmap_filename(self):
        from unittest.mock import patch
        import numpy as np
        original = dict(side="wisig", shard=1, parent=str(r.origin("wisig")), ids=torch.tensor([3,9]))

        def load_21(name, **kw):
            if kw["mmap"] and not isinstance(name, str):
                raise ValueError("f must be a string filename in order to use mmap argument")
            self.assertTrue(kw["weights_only"])
            return original

        with patch.object(torch, "load", side_effect=load_21):
            self.assertIs(r.read_bank("wisig", 1, np.array([3,9])), original)
            with self.assertRaisesRegex(ValueError,"Cross-side"):
                r.read_bank("lora", 1, np.array([3,9]))

    def test_source_pairs(self):
        ids = torch.zeros(150,18,4,dtype=torch.long)
        ids[:,:,0] = torch.arange(150)[:,None]
        ids[:,:,3] = torch.tensor([0,1,2,3,4,5,0,1,2,3,4,5,2,2,5,5,5,5])
        y = torch.arange(5400).view(2,2700,1)
        q = dict(ids=ids,raw=[(y,None)],x=torch.arange(150)[:,None])
        a,x,packets = r.select_packets(q,2)
        self.assertTrue(torch.equal(a[:900]+2700,a[900:1800]))
        self.assertTrue(torch.equal(a[:900,0]//18,packets.repeat_interleave(6)))
        ids[6,3,3] = 2
        with self.assertRaises(ValueError):
            r.select_packets(q,2)
        ix, labels = zip(*r.batches(torch.Generator().manual_seed(12)))
        self.assertEqual(len(torch.cat(ix).unique()),1950)
        self.assertTrue(all(torch.equal(x[:12],x[12:24]) for x in labels))

    def test_hidden_axes_and_gradients(self):
        for n in (256,8192):
            net=m.Shared()
            y,a,cp=torch.randn(3,2,n,dtype=torch.complex64)
            h=net.encode(y,a,cp,torch.randn(2,3),torch.randn(2,8))
            z=net.complete(h,a,cp,torch.randn(2,3))
            delta,v=net.edit(h,y,a,z[:,0])
            edits, features,chart=net.supervision(h,v,a)
            self.assertEqual(edits.shape,(2,12,n))
            self.assertEqual(features.shape,(2,16,12,8))
            self.assertEqual(chart.shape,(2,16,24))
            self.assertEqual(m.summary(v).shape,(2,16,8))
            loss=sum(t.abs().mean() for t in [z,delta,edits,features,chart])
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))

    def test_teacher_replay_and_student(self):
        parent=m.Original("LCD6",256)
        lib,tc,sensor=r.context(parent)
        y=torch.randn(3,256,dtype=torch.complex64)
        batch=r.extract(lib,y)
        z,outputs=lib(y)
        torch.testing.assert_close(z,batch["z"])
        torch.testing.assert_close(outputs[:,-1],batch["fused"])
        student=m.Shared()
        opt=torch.optim.AdamW(student.parameters())
        log=r.update(student,opt,tc,sensor,"feature",batch,None,None,None,"wisig")
        self.assertTrue(log.isfinite().all() and log[-1]>0)
        for key in ("SFX1","SFX2","SFX3"):
            net=m.build(key,256,parent,student)
            with torch.no_grad():
                out=net(y)
                self.assertEqual(out.shape,y.shape)
                self.assertTrue(out.isfinite().all())
                torch.testing.assert_close(out[:1],net(y[:1]),rtol=.001,atol=.001)
            self.assertFalse(any("individual." in k or "net.features." in k for k in net.state_dict()))
            self.assertLess(sum(p.numel() for p in net.parameters()),22015160)

    def test_freeze_and_isolation(self):
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            meta=r.signature("wisig",key)
            r.validate("wisig",key,meta)
            for name,v in (("steps",2399),("U_label_reads",1),("target_reads",1),
                           ("f_updated",True),("parent","other"),("side","lora")):
                with self.assertRaises(ValueError):
                    r.validate("wisig",key,dict(meta,**{name:v}))
        with self.assertRaises(ValueError):
            m.build("LCD6",256)

    def test_fixed_editor_training(self):
        from lcd6_fixed_tc1 import plan
        model = m.Original("LCD6", 256).eval().requires_grad_(False)
        lib, _, sensor = r.context(model)
        y = torch.randn(3,256,dtype=torch.complex64)
        batch = r.extract(lib,y)
        net = m.Shared()
        loss, metrics = r.objective(net,None,sensor,"feature",batch,None,None,None,"wisig")
        loss.backward()
        self.assertEqual(metrics[1:3].abs().sum().item(),0)
        self.assertIsNone(net.terms.weight.grad)
        self.assertGreater(net.branches.weight.grad.abs().sum(),0)
        for key in m.FIXED:
            self.assertEqual(modes(key),["raw","restored"])
            compact = m.build(key,256,model,net)
            anchor, _ = compact.base.parent.library.base.base(y)
            torch.testing.assert_close(anchor,batch["z"])
            with self.assertRaises(ValueError):
                r.validate("wisig",key,r.signature("wisig","SFX2"))
        tasks = plan()
        known = {x[0] for x in tasks}
        self.assertEqual(len(known),16)
        for name,stage,args,deps,outputs in tasks:
            self.assertTrue(set(deps)<=known)
            self.assertTrue(all(r.FIXED_ROOT in f.parents for f in outputs))
            if stage=="score" and args[1]!="pairs":
                self.assertEqual(deps,[args[0]+"-predict-"+args[1]])

    def test_score_dependencies(self):
        plan=jobs()
        self.assertEqual(len(set(j[0] for j in plan)),len(plan))
        self.assertEqual(sum(j[1]=="predict" for j in plan),12)
        for name,stage,args,deps,outputs in plan:
            if stage=="score" and args[1]!="pairs":
                self.assertEqual(deps,[args[0]+"-predict-"+args[1]])
                self.assertIn(args[1],str(outputs[0]))
