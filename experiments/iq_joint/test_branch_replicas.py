import unittest
import numpy as np
import bindings as b
from branch_intervals import resample,contrasts
from branch_replicas_run import ARMS,SEEDS,first,group,metadata,run
from panel import IMPACT_ARMS,SCREEN_ARMS
from predict import modes


class Replicas(unittest.TestCase):
    def test_paired_source(self):
        names=[]
        for side in b.SIDES:
            for key in ARMS:
                info=metadata(side,key)
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                self.assertEqual(info["seed"],SEEDS[key[-1]])
                self.assertTrue(all(("/"+side+"/" in p and p.endswith(key[-1]+"/final.pt")) for p in info["sources"]))
                self.assertEqual(info["updates"],2400 if first(key)==key else 0)
                self.assertFalse(info["target_reads"] or info["U_label_reads"] or info["f_updated"])
                names.append(info["parent"])
        self.assertEqual(len(set(names)),2)
        self.assertEqual(sum((group(k) for k in ARMS if first(k)==k),()),ARMS)
        self.assertEqual(len({first(k) for k in ARMS}),8)

    def test_group_and_provenance_exclusions(self):
        for args in (("score","lora","BIP3B"),("train","lora","BIP9"),("train","target","BIP9B"),
                     ("predict","wisig","BIP10B"),("train","lora","BIP3D")):
            with self.assertRaises(ValueError):
                run(*args)

    def test_pooling_preserves_paired_measurements(self):
        zero=np.zeros((7,6),dtype=bool)
        hits={"TC1":zero}
        for a in (*IMPACT_ARMS,"CFX5"):
            for s in ("","B","C"):
                hits[a+s]=zero.copy()
        hits["BIP0"][1:,:]=True
        hits["BIP0B"][1:,:3]=True
        hits["BIP0C"][1:,3:]=True
        rx=np.repeat([1,2],3)
        result=resample(hits,rx,"wisig")
        self.assertEqual(len(result),len(list(contrasts())))
        p,boot=result["BIP0","CFX5"]
        np.testing.assert_allclose(p,[100.,50.,50.])
        # Both receivers have two out of three correct. Reusing the same RX
        # across the three repeats must give a constant resampled value.
        np.testing.assert_allclose(boot,np.full(len(boot),200./3.))
