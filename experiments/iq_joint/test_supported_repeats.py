import unittest
from unittest.mock import patch

import supported_repair_run as parent
from supported_repeats_run import ARMS,metadata,run
from panel import SCREEN_ARMS
from predict import modes


class MatchedReplicates(unittest.TestCase):
    def test_exact_recipe_both_sides(self):
        self.assertEqual(len(set(ARMS)),16)
        for side in ("wisig","lora"):
            for key in ARMS:
                f=metadata(side,key)
                template=parent.metadata(side,key[:-1])
                self.assertEqual(f,dict(template,stage=key,seed=2026121902+int(key.endswith("C"))))
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                self.assertIn("/"+side+"/PM0/",f["parent"])
                self.assertTrue(f["bank"].endswith("/"+side))
                with patch.object(parent,"train") as train:
                    run("train",side,key)
                    args,kw=train.call_args
                    self.assertEqual(args[:2],(side,key[:-1]))
                    self.assertEqual(args[-1].parts[-2:],(side,key))
                    self.assertEqual(kw,dict(seed=f["seed"],replicate=key))

    def test_mismatched_seed_and_truth_rejected(self):
        for k in ("PV1","PV1A","PV1D","BS1B"):
            with self.assertRaises(ValueError):
                metadata("lora",k)
        with self.assertRaises(ValueError):
            run("score","lora","PV1B")
        with patch("bindings.read",return_value=metadata("wisig","PV1B")):
            with self.assertRaises(ValueError):
                run("predict","wisig","PV1C")
            with self.assertRaises(ValueError):
                run("predict","lora","PV1B")
