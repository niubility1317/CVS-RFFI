from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_separated_fields as s


class SeparatedTest(TestCase):
    def setUp(self):
        torch.manual_seed(2133)

    def test_invariant_to_competing_stages_at_fixed_reference(self):
        ref=torch.randn(5,256,dtype=torch.complex64)
        t=torch.randn(5,5,256,dtype=torch.complex64)
        atoms,size,trust,original=s.features(t,ref)
        gram=(atoms@atoms.mH).real/32
        torch.testing.assert_close(gram,torch.eye(4).expand_as(gram),atol=5e-6,rtol=1e-5)
        for b in (0,1):
            changed=t.clone()
            changed[:,1+2*b:3+2*b]*=.75j
            inputs=s.features(changed,ref)[-1]
            for i in (0,1,2):
                if i==b:self.assertFalse(torch.allclose(original[i],inputs[i]))
                else:torch.testing.assert_close(original[i],inputs[i])

    def test_remote_support_uses_both_parities(self):
        ref=torch.ones(2,8,32,dtype=torch.complex64)
        ref[1,3,1::2]=-1
        support=s.distant_support(ref.flatten(1))
        self.assertAlmostEqual(float(support[0,3].sum()),1.,places=6)
        self.assertEqual(float(support[1,3].sum()),0.)
        self.assertFalse(bool(support[:,3,2:5].any()))
        self.assertLessEqual(float(support.sum(-1).max()),1.00001)

    def test_matched_withdrawal_and_zero_update(self):
        ref=torch.randn(3,256,dtype=torch.complex64)
        a=s.window(ref)*.003
        a[0]=0.
        fields=torch.randn(3,2,3,8,32,dtype=torch.complex64)
        candidates,portion=s.joined(ref,a,fields)
        self.assertEqual(candidates.shape[1],14)
        self.assertTrue(bool((portion[0]<1e-7).all()))
        torch.testing.assert_close(candidates[0],ref[0].expand_as(candidates[0]))
        for i in range(10):
            torch.testing.assert_close(s.rms(s.window(candidates[:,i]-ref)),s.rms(a),atol=1e-6,rtol=1e-5)
        for i in range(3):
            natural=s.window(candidates[:,11+i]-ref)
            match=s.window(candidates[:,7-i]-ref)
            torch.testing.assert_close(s.norm(natural),s.norm(match),atol=2e-4,rtol=1e-4)

    def test_training_does_not_require_teacher_or_replay(self):
        with self.assertRaisesRegex(ValueError,"1800"):
            s.cache(None,'wisig',dict(clean=torch.ones(2,256)),torch.arange(2),None,None,2)
        x=torch.randn(4,256,dtype=torch.complex64)
        stages=torch.randn(4,5,256,dtype=torch.complex64)
        data=[s.training_sample(stages,x,x) for i in range(2)]
        packed=s.t.n.j.pack([tuple(torch.stack(w,1) for w in zip(*data))])
        self.assertEqual(packed[0].shape[:3],(4,2,8))
        self.assertLess(float(packed[-2].abs().max()),1e-6)
