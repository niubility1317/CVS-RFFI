import unittest
import torch
import twin_repeats_run as r
from predict import modes


class RepeatTests(unittest.TestCase):
    def test_mapping_and_contract(self):
        for i,k in enumerate(r.ARMS):
            seed,rule=r.mapping(k)
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(r.group(k)[i%8],k)
            self.assertEqual(rule,"TWP"+str(i%32))
            self.assertEqual(seed,2026123133+i//32)
            for side in ("wisig","lora"):
                current=r.metadata(side,k)
                parent=r.base.metadata(side,rule)
                self.assertEqual(current['seed'],seed)
                self.assertEqual(current['updates'],2400 if i%8==0 else 0)
                self.assertEqual(current['origin'],r.first(k))
                self.assertTrue(current['bank'].endswith(r.base.RUN+"/"+side))
                for f,v in parent.items():
                    if f not in ('stage','seed','origin','shared_prediction'):
                        self.assertEqual(v,current[f])

    def test_no_wrong_owner(self):
        for args in [("train","wisig","TWP0"),("train","lora","TRP1"),
                     ("predict","mixed","TRP0"),("score","lora","TRP8")]:
            with self.assertRaises(ValueError):
                r.run(*args)

    def test_matched_readouts(self):
        m=r.base.m
        z=torch.randn(5,256,dtype=torch.complex64)
        w=torch.randn(5,m.N,17)
        a=torch.randn(5,17,256,dtype=z.dtype)
        scores=torch.rand(5,5,m.N,3)
        options=(a,w,torch.tensor([0,15,0,15,0]))
        for k in r.ARMS:
            expected=r.base.choose(r.mapping(k)[1],z,options,scores)
            actual=r.choose(k,z,options,scores)
            torch.testing.assert_close(actual,expected)
