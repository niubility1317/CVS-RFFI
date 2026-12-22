import unittest
from unittest.mock import patch

import torch
from torch import nn

import btf23_factor_run as r
from btf23_transfer import calibrate


class FactorChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(813)

    def test_full_rank_and_bias(self):
        for conv in (nn.Conv1d(5,9,8,4,2),nn.ConvTranspose1d(9,5,8,4,2)):
            x = torch.randn(2,conv.in_channels,64)
            torch.testing.assert_close(conv(x),r.q.factor(conv,9,True)(x))

    def test_calibrated_replay(self):
        teacher = r.q.FieldBridge("BTF23",256)
        x = torch.randn(4,256,dtype=torch.complex64)
        fit = calibrate(teacher,[x])
        for g in (0,7):
            models = {k:r.q.Factor(k,256,teacher.state_dict(),fit) for k in r.q.group_keys(g)}
            pred = r.q.grouped(models,x)
            for k,m in models.items():
                self.assertEqual(r.size(m)["parameters"],r.signature("wisig",k)["parameters"])
                self.assertFalse(any(p.requires_grad for p in m.parameters()))
                torch.testing.assert_close(pred[k],m(x))
            other = r.q.Factor(k,256)
            other.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(other(x[:1]),pred[k][:1],atol=.001,rtol=.001)

    def test_invalid_inputs(self):
        for obj in (dict(side="lora"),dict(U_label_reads=1),dict(target_reads=1),
                    dict(parent_key="BTR1"),dict(parameters=1),dict(new_steps=1)):
            with self.assertRaises(ValueError):
                r.validate("wisig","BTL4",dict(r.signature("wisig","BTL4"),**obj))
        src = dict(side="wisig",teacher=str(r.teacher_path("wisig")),target_reads=0,U_label_reads=0,
                   packets=4800,source_observations=62400)
        for obj in (dict(side="lora"),dict(target_reads=1),dict(teacher="BTR1"),dict(packets=100)):
            with patch.object(r.b,"read",return_value=dict(src,**obj)),self.assertRaises(ValueError):
                r.statistics("wisig")
        rows = r.tasks()
        self.assertEqual(len(set(t[0] for t in rows)),84)
        self.assertTrue(all(f.is_relative_to(r.ROOT) for t in rows for f in t[4]))
