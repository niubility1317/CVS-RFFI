import unittest
from unittest.mock import patch
import torch
import bindings as b
from coordinate_fusion import ARMS as ORIGINAL,blend,contributions,remove_parallel
from coordinate_seeds_run import ARMS,group,first,FITS,fit_metadata,metadata,run
from panel import SCREEN_ARMS
from predict import modes
from score_coordinate_seeds import comparisons,first as score_leader


class PairedCompositions(unittest.TestCase):
    def test_routes_are_unchanged(self):
        z,band,detail=torch.randn(3,4,256,dtype=torch.complex64)
        local=torch.rand(4,256)
        p=torch.rand(4,1)
        expected=[z+band+detail,z+(1-p)*band+p*detail,z+(1-local)*band+local*detail,
                  z+band+local*remove_parallel(detail,band)]
        for i,key in enumerate(ORIGINAL):
            u,v=contributions(key,band,detail,p,local)
            actual=blend(key,z,band,detail,p,local)
            torch.testing.assert_close(actual,z+u+v,rtol=0,atol=0)
            torch.testing.assert_close(actual,expected[i%4] if i<16 else z+detail,rtol=0,atol=0)

    def test_seed_groups(self):
        self.assertEqual(len(ARMS),34)
        self.assertEqual(len({first(k) for k in ARMS}),10)
        self.assertEqual(len(FITS),8)
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            self.assertEqual(first(key),score_leader(key))
            self.assertIn(key,group(key))
            self.assertTrue(all(a[-1]==key[-1] for a in group(key)))
            for side in b.SIDES:
                m=metadata(side,key)
                self.assertTrue(all(f"/{side}/" in t and t.endswith(key[-1]+"/final.pt") for t in m["sources"]))
                self.assertFalse(m["target_reads"] or m["U_label_reads"] or m["f_updated"] or m["g_updated"])
        for a in FITS:
            t=fit_metadata("lora",a)
            self.assertTrue(t["teacher"] and t["updates"]==1200 and t["g_updated"] and not t["f_updated"])

    def test_reject_wrong_replica(self):
        for mode,side,k in (("score","lora","CFX0B"),("fit","lora","LSA1B"),("bind","wisig","CFX2C")):
            with self.assertRaises(ValueError):
                run(mode,side,k)
        with patch("coordinate_fusion_run.load",return_value=None),patch.object(b,"read",return_value=metadata("wisig","CFX0B")):
            for side,k in (("lora","CFX0B"),("wisig","CFX0C")):
                with self.assertRaises(ValueError):
                    run("predict",side,k)

    def test_comparators(self):
        pairs=comparisons()
        self.assertEqual(len(set(pairs)),240)
        self.assertEqual(len(pairs),240)
        for a in ARMS:
            for b0 in ("TC1","PR5","PR5"+a[-1],a[:-1]):
                self.assertIn((a,b0),pairs)
        for a,base in pairs:
            if base[-1] in "BC":
                self.assertEqual(a[-1],base[-1])
