import copy
import unittest
import torch
import dcr4_front as a
import dcr4_blocks as w


class TestBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(724)
        torch.set_num_threads(2)

    def test_surgery_and_training(self):
        base = a.build("ECA3","TCA3",256)
        y = torch.randn(4,256,dtype=torch.complex64)
        target = w.teacher_outputs(base,y)
        for key in ("WCA0","WCA2","WCA6","WCA8","WCA10","WCA13","WCA15"):
            student = w.thin(copy.deepcopy(base),key)
            w.updates(student,key).requires_grad_(True)
            loss = w.objective(student,key,y,target)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                for p in w.updates(student,key).parameters()))
            self.assertFalse(any(p.grad is not None for p in base.parameters()))
            net = w.build(key,"TCA3","ECA3",256)
            net.load_state_dict(student.state_dict(),strict=True)
            with torch.no_grad():
                torch.testing.assert_close(net(y),student(y))

    def test_ends(self):
        for tc,ed in (("TCA15","none"),("DCR4","ECA3"),("DCR4","none")):
            a = w.build("WCA15",tc,ed,256)
            b = w.build("WCA15",tc,ed,8192)
            self.assertEqual([(k,p.shape) for k,p in a.named_parameters()],
                             [(k,p.shape) for k,p in b.named_parameters()])
            with torch.no_grad():
                y = torch.randn(2,8192,dtype=torch.complex64)
                z,u = w.front.core(b)(y)
                self.assertTrue(torch.isfinite(z).all() and torch.isfinite(u).all())


    def test_source_inheritance(self):
        import dcr4_blocks_run as r
        from predict import modes
        for tc,ed in (("TCA0","ECA15"),("TCA10","none"),("DCR4","none")):
            jobs = r.tasks(tc,ed)
            self.assertEqual(len(jobs),68)
            done = set()
            for name,mode,args,deps,files in jobs:
                self.assertTrue(set(deps)<=done)
                done.add(name)
                if mode=="score" and args[-1]!="pairs":
                    self.assertEqual(modes(args[-1]),["raw","restored"])
                    self.assertIn("predict-",deps[0])
            info = r.signature("lora","WCA10",tc,ed)
            for change in (dict(side="wisig"),dict(tc_parent="OLD"),dict(edit_parent="wrong"),
                           dict(U_label_reads=1),dict(target_reads=1),dict(parent="old")):
                with self.assertRaises(ValueError):
                    r.validate("lora","WCA10",tc,ed,dict(info,**change))
        with self.assertRaises(ValueError):
            r.tasks("DCR4","TCA0")
