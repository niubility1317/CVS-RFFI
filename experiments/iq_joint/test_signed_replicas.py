import unittest
from unittest.mock import patch
import numpy as np
import bindings as b
import signed_risk_run as orig
from signed_replicas_run import ARMS,metadata,first,run,SEEDS
from direction_intervals import estimates
from panel import SCREEN_ARMS
from predict import modes


class SignedSeedTests(unittest.TestCase):
    def test_same_source_different_fits(self):
        for side in b.SIDES:
            for key in ARMS:
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                original=orig.metadata(side,key[:-1])
                row=metadata(side,key)
                self.assertEqual(row["seed"],SEEDS[key[-1]])
                self.assertNotEqual(row["seed"],original["seed"])
                self.assertEqual(row["origin"],first(key))
                self.assertEqual(row["updates"],4800 if key==first(key) else 0)
                self.assertEqual(row["bank"],original["bank"])
                for field,value in original.items():
                    if field not in ("seed","stage","origin","shared_prediction"):
                        self.assertEqual(row[field],value)

    def test_seed_and_rule_dispatch(self):
        with patch("signed_replicas_run.orig.fit") as train,patch("signed_replicas_run.predict_group") as predict:
            for key in ARMS[::4]:
                run("train","lora",key)
                self.assertEqual(train.call_args.kwargs["seed"],SEEDS[key[-1]])
                self.assertEqual(train.call_args.kwargs["suffix"],key[-1])
                run("predict","wisig",key)
                args=predict.call_args.args
                self.assertEqual(args[4],orig.group(key[:-1]))
                self.assertEqual(args[1],tuple(a+key[-1] for a in args[4]))
            for args in (("train","lora",ARMS[1]),("score","lora",ARMS[0]),
                         ("train","wisig","SRK2"),("predict","target",ARMS[0])):
                with self.assertRaises(ValueError):
                    run(*args)

    def test_seeds_are_averaged_within_receiver(self):
        hits={"SFD11":np.zeros((7,6),bool)}
        for k in orig.ARMS:
            for j,s in enumerate(("","B","C")):
                a=np.zeros((7,6),bool)
                if j==0:
                    a[6,:]=True
                a[0,0]=True
                hits[k+s]=a
        t=estimates(hits,np.array(["r0","r1","r1","r1","r1","r1"]),"wisig",100,candidates=orig.ARMS)
        np.testing.assert_allclose(t["SRK0","low_urban"][0],[100,0,0])
        np.testing.assert_allclose(t["SRK0","six"][1],100/18)
        np.testing.assert_allclose(t["SRK0","low_suburban"][1],0)
        self.assertGreater(t["SRK0","clean"][1].max(),t["SRK0","clean"][1].min())

    def test_matched_control_uses_its_own_seed(self):
        hits={"SFD11":np.zeros((7,6),bool)}
        for i,suffix in enumerate(("","B","C")):
            m=np.zeros((7,6),bool)
            m[6,:2*i]=True
            hits["AVP14"+suffix]=m
            hits["SRK1"+suffix]=m.copy()
        rx=np.array(["r0","r1","r1","r1","r1","r1"])
        frozen=estimates(hits,rx,"wisig",100,candidates=["SRK1"])
        self.assertGreater(frozen["SRK1","six"][0].mean(),0)
        paired=estimates(hits,rx,"wisig",100,candidates=["SRK1"],matched_ref="AVP14")
        for delta,samples in paired.values():
            np.testing.assert_allclose(delta,0.)
            np.testing.assert_allclose(samples,0.)
