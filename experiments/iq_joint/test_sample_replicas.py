import unittest
import numpy as np
import torch
from branch_intervals import resample,contrasts
from noise_support_audit import band
from panel import SCREEN_ARMS
from predict import modes
from sample_replicas_run import metadata,ARMS,SEEDS,first,group,run


class SampleReplicas(unittest.TestCase):
    def test_independent_seeds(self):
        leaders=[key for key in ARMS if first(key)==key]
        self.assertEqual(len(leaders),8)
        self.assertEqual(sum((group(k) for k in leaders),()),ARMS)
        for key in ARMS:
            a,c=(metadata(s,key) for s in ("wisig","lora"))
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            self.assertEqual(a["updates"],2400 if first(key)==key else 0)
            self.assertEqual(a["seed"],SEEDS[key[-1]])
            self.assertTrue(all(p.endswith(key[-1]+"/final.pt") and "/lora/" in p for p in c["sources"]))
            for k in ("reader_seed","source","source_bank","bank","parent","sources"):
                self.assertNotEqual(a[k],c[k])
        for args in (("train","lora","SFD0"),("predict","lora","SFD1C"),
                     ("score","lora","SFD0B"),("smoke","other",None)):
            with self.assertRaises(ValueError):
                run(*args)

    def test_known_fourier_support(self):
        y=torch.ones(2,256,dtype=torch.complex64)
        y[1,::2]=-1.
        mask=band(y)
        self.assertEqual(int(mask.sum()),2)
        self.assertTrue(mask[0,0] and mask[1,128])

    def test_low_urban_receiver_bootstrap(self):
        names={k for p in contrasts(True) for k in p}
        hits={a+s:np.zeros((7,6),dtype=bool) for a in names for s in ("","B","C")}
        for s in ("","B","C"):
            hits["SFD11"+s][6]=True
            hits["SFD0"+s][0]=True
        rx=np.repeat([1,2],3)
        all_views=resample(hits,rx,"lora",sample=True)
        urban=resample(hits,rx,"lora",sample=True,view=6)
        self.assertEqual(len(all_views),150)
        np.testing.assert_allclose(all_views["SFD11","CFX5"][0],100./6.)
        np.testing.assert_allclose(urban["SFD11","CFX5"][1],100.)
        np.testing.assert_allclose(urban["SFD0","TC1"][1],0.)
