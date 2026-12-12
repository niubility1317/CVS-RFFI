from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_crossfit_fields as c


class CrossFitFieldsTest(TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_independent_inputs_and_exact_residual_projection(self):
        for length in (256,8192):
            y=torch.randn(3,5,length,dtype=torch.complex64)
            ref=torch.randn(3,length,dtype=torch.complex64)
            clean=torch.randn_like(ref)
            b,size,inputs=c.coordinates(y,ref)
            torch.testing.assert_close(c.bands(b).sum(0),torch.ones(b.shape[-1]))
            inv,cross=c.normal_equations(b)
            target=c.window(c.s.global_pair(clean,ref)-ref)/size[...,None]
            proj=c.dot(b,target[:,:,None,None])
            coeff=c.coefficients(inv,(proj,torch.full_like(proj,.03)))
            fields=(b*coeff[...,None]).sum(3)
            remainder=target[:,:,None]-fields.flip(2)
            torch.testing.assert_close(proj-c.peer_response(cross,coeff.flip(2)),
                c.dot(b,remainder[:,:,:,None]),atol=3e-6,rtol=2e-5)
            for branch in (0,1):
                change=y.clone()
                change[:,(3-2*branch):(5-2*branch)]*=1.7j
                alt,_,features=c.coordinates(change,ref)
                torch.testing.assert_close(inputs[branch],features[branch])
                torch.testing.assert_close(b[:,:,branch],alt[:,:,branch])

    def test_split_replicas_and_role_boundaries(self):
        folds=c.fold_indices(1800)
        left,right=[set((ids[:,None]+1800*torch.arange(5)).flatten().tolist()) for ids in folds]
        self.assertFalse(left.intersection(right))
        self.assertEqual(left|right,set(range(9000)))
        with self.assertRaises(ValueError):
            c.fold_indices(0)
        x=torch.randn(10,2,8,4)
        with self.assertRaisesRegex(ValueError,'roles'):
            c.train_one(x,None,None,torch.tensor([1,1]),2,1)
        with self.assertRaisesRegex(ValueError,'roles'):
            c.train_one(x,None,None,torch.tensor([2]),2,1)

    def test_same_budget_and_natural_withdrawal(self):
        axis=.003*torch.randn(3,8,32,dtype=torch.complex64)
        axis[0]=0
        fields=torch.randn(3,5,2,8,32,dtype=torch.complex64)*.035
        options,parts=c.alternatives(axis,fields)
        torch.testing.assert_close(options[0]-parts[:,0],options[15])
        torch.testing.assert_close(options[0]-parts[:,1],options[14])
        torch.testing.assert_close(options[12],c.preserve(options[14],axis))
        torch.testing.assert_close(options[13],c.preserve(options[15],axis))
        for i in (0,2,3,4,6,8,9,10,11,12,13,16,17):
            torch.testing.assert_close(c.rms(options[i]),c.rms(axis),atol=5e-7,rtol=1e-5)
        self.assertEqual(torch.stack(options)[:,0].abs().max(),0)
        missing=fields.clone()
        missing[:,:,1]=0
        missing[:,1,0]=0
        alt,_=c.alternatives(axis,missing)
        torch.testing.assert_close(alt[13],axis)
        torch.testing.assert_close(alt[16],axis)
