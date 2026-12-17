import unittest
from unittest.mock import patch

import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from temporal_repeats_run import ARMS,metadata,run,parent,reference


class Replication(unittest.TestCase):
    def test_same_source_different_initialization(self):
        self.assertEqual(len(set(ARMS)),22)
        for side in b.SIDES:
            for key in ARMS:
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                m=metadata(side,key)
                old=parent.metadata(side,key[:-1])
                self.assertEqual(m["seed"],2026121902+int(key.endswith("C")))
                for field in ("parent","source","bank","effect","decision","temporal","updates","reused"):
                    self.assertEqual(m[field],old[field])
                first=old["origin"]+key[-1]
                self.assertEqual(m["origin"],first)
                self.assertIn("/"+side+"/"+first+"/",m["fit_source"])
                with patch.object(parent,"fit_or_bind") as fit:
                    run("train",side,key)
                    actual=fit.call_args.args
                    self.assertEqual(actual[1],key[:-1])
                    self.assertEqual(actual[2].parts[-2:],(side,key))
                    if first==key:
                        self.assertIsNone(actual[-1])
                    else:
                        self.assertEqual(actual[-1]["seed"],m["seed"])
                        self.assertEqual(actual[-1]["stage"],first)
                        self.assertEqual(actual[-1]["source"],m["source"])

    def test_reject_mismatched_source_before_loading(self):
        for key in ("TC2","TC10D","PV1B","TC0B"):
            with self.assertRaises(ValueError):
                metadata("lora",key)
        for bad in (reference.metadata("wisig","PV1B"),reference.metadata("lora","PV1C"),
                    metadata("lora","TC3B")):
            with patch.object(b,"read",return_value=bad),patch.object(parent,"load") as loader:
                with self.assertRaises(ValueError):
                    run("train","lora","TC1B")
                loader.assert_not_called()

    def test_reject_seed_or_side_change_before_prediction(self):
        with patch.object(b,"read",return_value=metadata("wisig","TC4C")):
            for side,key in (("wisig","TC4B"),("lora","TC4C"),("wisig","TC5C")):
                with self.assertRaises(ValueError):
                    run("predict",side,key)
        with self.assertRaises(ValueError):
            run("score","lora","TC1B")
