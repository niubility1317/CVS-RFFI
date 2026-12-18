import unittest
import torch
import diversity_repeats_run as r
from predict import modes


class RepeatTests(unittest.TestCase):
    def test_mapping_and_contract(self):
        for i,k in enumerate(r.ARMS):
            seed,rule=r.mapping(k)
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(r.group(k)[i%8],k)
            self.assertEqual(rule,"PDV"+str(i%40) if i%40<32 else "AST"+str(i%40-16))
            self.assertEqual(seed,2026123133+i//40)
            for side in ("wisig","lora"):
                current=r.metadata(side,k)
                parent=r.source(rule).metadata(side,rule)
                self.assertEqual(current['seed'],seed)
                self.assertEqual(current['updates'],2400 if i%8==0 else 0)
                self.assertEqual(current['origin'],r.first(k))
                self.assertEqual(current["packets"],1200 if i%40<32 else 600)
                if i%40<32:self.assertTrue(current["partner_bank"].endswith(r.base.RUN+"/"+side))
                self.assertTrue(current['bank'].endswith(r.base.old.RUN+"/"+side))
                for f,v in parent.items():
                    if f not in ('stage','seed','origin','shared_prediction'):
                        self.assertEqual(v,current[f])

    def test_no_wrong_owner(self):
        for args in [("train","wisig","TWP0"),("train","lora","PDR1"),
                     ("predict","mixed","PDR0"),("score","lora","PDR8")]:
            with self.assertRaises(ValueError):
                r.run(*args)

    def test_matched_readouts(self):
        m=r.base.m
        z=torch.randn(5,256,dtype=torch.complex64)
        w=torch.randn(5,m.N,17)
        a=torch.randn(5,17,256,dtype=z.dtype)
        scores=torch.rand(5,5,m.N,5)
        options=(a,w,torch.tensor([0,15,0,15,0]))
        for k in r.ARMS:
            rule=r.mapping(k)[1]
            values=scores if rule in r.base.ARMS else scores[:,:,:,:4]
            expected=r.source(rule).choose(rule,z,options,values)
            actual=r.choose(k,z,options,values)
            torch.testing.assert_close(actual,expected)
