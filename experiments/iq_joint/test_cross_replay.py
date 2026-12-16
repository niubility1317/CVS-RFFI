import unittest
from unittest.mock import patch
from pathlib import Path

import torch
import cross_replay_run as c
from panel import SCREEN_ARMS
from predict import modes


class CrossReplayTests(unittest.TestCase):
    def test_factorial_and_matched_reference(self):
        self.assertEqual(len(c.ARMS),24)
        self.assertEqual(len(set(c.STREAMS)),12)
        for key in c.PARENTS:
            for old in c.rs.ARMS[:6]:
                group=[r for r in c.ARMS if c.axes(r)==(key,c.rs.strategy(old),old)]
                self.assertEqual(len(group),1)
                row=group[0]
                self.assertIn(c.stream(row),c.STREAMS)
                self.assertIn(row,SCREEN_ARMS)
                self.assertEqual(modes(row),modes(old)+["old_student_g","new_student_n5"])
        with self.assertRaises(ValueError):
            c.axes("RS5")
        with self.assertRaises(ValueError):
            c.run("score","lora","CX01")

    def test_source_provenance(self):
        s,src,p="wisig",Path("current"),Path("n5")
        m=c.st.meta(s,src,p)
        m.update(stage="LR2",params=c.PARAMS,teacher=True,student_to_g=False,g_updated=True,
                 feedback_steps=0,base_steps=6000+c.st.LONG_STEPS[s])
        c.check_parent(m,s,src,p,"LR2")
        for k,v in (("side","lora"),("stage","DC0"),("parent","other"),("source","other"),
                    ("reader_seed",2026092702),("target_reads",1),("U_label_reads",1)):
            with self.assertRaises(ValueError):
                c.check_parent({**m,k:v},s,src,p,"LR2")

    def test_completed_stream_reuse_and_torch_path(self):
        for side,run in (("wisig",c.RUN),("lora",c.PREVIOUS)):
            self.assertEqual(c.stream_folder(side),c.b.RUNS/run/side)
        with patch.object(c.torch,"load") as reader:
            c.mapped(Path("original.pt"))
            reader.assert_called_once_with("original.pt",map_location="cpu",weights_only=True,mmap=True)
        with self.assertRaises(ValueError):
            c.stream_folder("unknown")

    def test_packet_and_exposure_match(self):
        data={"ids":torch.tensor([4,4,0,0]),"coverage":{"U":6},"dose":torch.eye(2),"meta":{"side":"lora"}}
        c.check_pair(data,data,data["meta"])
        for k,v in (("ids",data["ids"].flip(0)),("coverage",{}),("dose",data["dose"]+.01),
                    ("meta",{"side":"wisig"})):
            with self.assertRaises(ValueError):
                c.check_pair(data,{**data,k:v},data["meta"])
