import copy
import unittest
import torch
import sfx5_curves as d
import sfx5_curves_run as r
from predict import modes


class CurveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(102)
        cls.teacher = d.direction.build("DCP1","DGD1",256)

    def test_pruned_replay(self):
        y = torch.randn(3,256,dtype=torch.complex64)
        iq = torch.randn(20,2048)
        gram,_ = d.calibrate(self.teacher,iq,torch.arange(20)%5)
        for key in ("DCR4","DCR8","DCR10"):
            net = d.compress(copy.deepcopy(self.teacher),key,gram)
            replay = d.build("DGD1",key,256)
            replay.load_state_dict(net.state_dict(),strict=True)
            common = self.teacher.base.common(y)
            torch.testing.assert_close(net(y),r.stage.d.finish(replay,common,y))
            self.assertEqual(sum(p.numel() for p in net.parameters()),r.expected(key,"DGD1"))
            if d.CONFIG[key][2]:
                self.assertEqual(sum(p.numel() for p in d.contexts(net).parameters()),r.trainable(key))

    def test_fold_exclusion(self):
        iq = torch.randn(312,2048)
        rx = torch.arange(len(iq))%5
        gram,targets = d.calibrate(self.teacher,iq,rx)
        changed = iq.clone()
        changed[rx==1] += 2
        other,_ = d.calibrate(self.teacher,changed,rx)
        for a,b in zip(gram,other,strict=True):
            torch.testing.assert_close(a[1],b[1])
        original = d.compress(copy.deepcopy(self.teacher),"DCR2",gram)
        second = copy.deepcopy(original)
        d.distill(original,iq,rx,targets,1,63)
        d.distill(second,changed,rx,targets,1,63)
        for a,b in zip(d.contexts(original).parameters(),d.contexts(second).parameters(),strict=True):
            torch.testing.assert_close(a[1],b[1])
        self.assertFalse(any(p.requires_grad for p in original.parameters()))

    def test_metadata_and_scores(self):
        self.assertEqual(len(r.tasks("DGD1")),44)
        for k in d.KEYS:
            self.assertEqual(modes(k),["raw","restored"])
            a = dict(**r.signature("wisig",k,"DGD1"),parameters=r.expected(k,"DGD1"),trainable=r.trainable(k))
            r.validate("wisig",k,"DGD1",a)
            for edit in [dict(target_reads=1),dict(U_label_reads=1),dict(parent_key="DGD0"),dict(side="lora")]:
                with self.assertRaises(ValueError):
                    r.validate("wisig",k,"DGD1",dict(a,**edit))
        with self.assertRaises(ValueError):
            r.signature("lora","DCR0","DCP1")
