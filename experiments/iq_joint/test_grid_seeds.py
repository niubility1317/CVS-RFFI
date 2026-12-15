import unittest
from unittest.mock import patch
import numpy as np
import bindings as b
from panel import SCREEN_ARMS
from grid_seeds_run import recipe
from grid_seeds import ARMS
from predict import modes


class ReplicationTests(unittest.TestCase):
    def test_matched_pair_and_seed_isolation(self):
        parent_ids = []
        def origin(side,key):
            parent_ids.append((side,key))
            return b.PARENT/side,None
        streams = {}
        with patch("grid_seeds_run.origin",side_effect=origin), \
                patch("grid_seeds_run.np.load",return_value=np.arange(80)^1), \
                patch("many.extra_bank",return_value=1),patch.dict(b.ROLES,{"lora":(20,360)}):
            for arm in ARMS:
                cfg = recipe("lora",arm,training=True)
                self.assertIn(arm,SCREEN_ARMS)
                self.assertEqual(modes(arm),["raw","restored"])
                self.assertEqual(cfg.SEED,2026121561+int(arm[1]))
                self.assertEqual(parent_ids[-1],("lora","D"+arm[1]+"0"))
                self.assertEqual(cfg.sample.rounds,1 if arm.endswith("1") else 6)
                streams[arm]=[cfg.sample.plan(8) for _ in range(14)]
            with self.assertRaises(ValueError):
                recipe("lora","H1",training=True)
        for k in ("Q1","Q2"):
            for (a,idx,m),(c,_,other) in zip(streams[k+"1"],streams[k+"2"]):
                np.testing.assert_array_equal(a,c)
                np.testing.assert_array_equal(m,other)
                self.assertFalse(idx.any())
        self.assertFalse(np.array_equal(streams["Q11"][0][0],streams["Q21"][0][0]))
