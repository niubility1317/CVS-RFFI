import unittest
import torch
import lcd6_prior_ablation as a
from predict import modes


class PriorTest(unittest.TestCase):
    def test_same_prior_and_remaining_student_channel(self):
        y = torch.randn(2,256,dtype=torch.complex64)
        teacher=a.m.Original("LCD6",256)
        original=teacher.base.parent.library.base.base.unit.spectral.base.prior
        base,terms,_,logits,_=original.represent(y,details=True)
        for key,idx in (("SPW1",1),("SPM4",2)):
            model=a.build(key,256,teacher=teacher)
            lib=model.base.parent.library.base.base
            self.assertEqual(lib.index,idx)
            values=torch.randn_like(terms)
            out=lib.replace(y,base,logits,values)
            torch.testing.assert_close(out[:,idx],terms[:,idx])
            self.assertTrue(torch.equal(out[:,3-idx],values[:,3-idx]))
            self.assertTrue(torch.equal(out[:,0],values[:,0]))
            self.assertTrue(torch.isfinite(model(y)).all())
            self.assertEqual(modes(key),["raw","restored"])
            size=sum(t.numel() for t in model.parameters())
            self.assertEqual(size,12116074 if idx==1 else 12029619)

    def test_foreign_row(self):
        with self.assertRaises(ValueError):
            a.config("SFX1")
        self.assertEqual(len({j[0] for j in a.tasks()}),18)
        for key in a.KEYS:
            self.assertEqual(a.config(key)[0],"SFX"+key[-1])
