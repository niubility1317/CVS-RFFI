import unittest
from pathlib import Path

import numpy as np
import local_seed_run as exp
from panel import SCREEN_ARMS
from predict import modes


class LocalSeedTests(unittest.TestCase):
    def test_paired_matrix(self):
        self.assertEqual(len(exp.ARMS),18)
        for row in exp.ARMS:
            key,seed,partner=exp.pairing(row)
            self.assertIn(row,SCREEN_ARMS)
            self.assertEqual(exp.pairing(partner)[:2],("RS5",seed))
            if key=="RS5":
                self.assertEqual(modes(row),modes(key))
            else:
                self.assertEqual(exp.na.LocalStudy(key).strategy,"fresh")
                self.assertEqual(modes(row),modes("XA27"))
        for invalid in ("NA00B","NA13","RS5A","XA27B"):
            with self.assertRaises(ValueError):
                exp.pairing(invalid)
        with self.assertRaises(ValueError):
            exp.run("score","lora","NA13B")

    def test_wrong_reader_seed_side_and_role(self):
        src,base=Path("source"),Path("parent")
        for row in ("RS5C","NA13C"):
            m=exp.cache_info("lora",src,base,exp.SEEDS["C"])
            if row=="NA13C":
                m["steps"]=exp.st.STEPS["lora"]
            m.update(stage=row,g_updated=row!="RS5C",f_updated=True,
                     feedback_steps=0,student_to_g=False,student_lr=8.e-6)
            exp.check_freeze(m,"lora",src,base,row)
            for k,v in (("seed",exp.SEEDS["B"]),("reader_seed",2026092701),("side","wisig"),
                        ("source","wrong"),("U_label_reads",1),("target_reads",1),("student_to_g",True)):
                with self.assertRaises(ValueError):
                    exp.check_freeze({**m,k:v},"lora",src,base,row)

    def test_two_new_orders_and_complete_new_views(self):
        for side,n,nl,half in (("wisig",62700,6300,48),("lora",27700,2800,8)):
            first=[]
            for seed in exp.SEEDS.values():
                sim=exp.rs.Replay(np.arange(n)^1,nl,side,seed,None,"fresh",
                                  levels=np.arange(n)//2%3,extra=1)
                first.append(sim.choose(half)[0])
                for j in range(1,exp.rs.STEPS[side]):
                    sim.choose(half)
                    if j+1==exp.st.STEPS[side]:
                        sim.validate_coverage(sim.coverage())
                exp.rs.check_exposure("fresh",sim.coverage())
            self.assertFalse(np.array_equal(*first))
