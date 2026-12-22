import unittest
from unittest.mock import patch

import torch
import rca5_gain_bridge_run as r


class TestFixedGains(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(471)

    def test_exact_groups(self):
        tasks = r.tasks()
        self.assertEqual(len({t[0] for t in tasks}),84)
        self.assertEqual(len(set(r.q.CONFIG.values())),24)
        for side in r.b.SIDES:
            for group in range(8):
                keys = r.q.group_keys(group)
                prefix = {r.q.CONFIG[k][:2] for k in keys}
                self.assertEqual(len(prefix),1)
                name = f"{side}-predict-G{group}"
                self.assertEqual([t[2][-1] for t in tasks if t[3]==[name]],list(keys))
                self.assertEqual(len(next(t for t in tasks if t[0]==name)[4]),3)
        with self.assertRaises(ValueError):
            r.q.group_keys(-1)

    def test_wrong_fit_or_gain(self):
        original = dict(side="wisig",parent_key="RCA5",seed=11,steps=4800,family=0,parent="base",
                        U_label_reads=0,target_reads=0,f_updated=False,parameters=10497364,
                        real_scalars=10695924,file_bytes=10)
        root = r.ROOT/"old"
        obj = dict(**original,key="BGC0",new_steps=0,frozen_fit=str(root/"final.pt"),
                   recipe=list(r.q.CONFIG["BGC0"]))
        with patch.object(r,"inherited",return_value=(root,original)):
            r.validate("wisig","BGC0",obj)
            for invalid in (dict(steps=0),dict(new_steps=10),dict(side="lora"),dict(recipe=[]),
                            dict(target_reads=1),dict(frozen_fit="elsewhere"),dict(family=3)):
                with self.assertRaises(ValueError):
                    r.validate("wisig","BGC0",dict(obj,**invalid))

    def test_signal_sharing(self):
        net = r.q.GainBridge("BGC0",256)
        with self.assertRaises(ValueError):
            net.grouped(torch.randn(2,256,dtype=torch.complex64),r.q.group_keys(2))
        with self.assertRaises(ValueError):
            net.grouped(torch.randn(2,256,dtype=torch.complex64),r.q.group_keys(1))
