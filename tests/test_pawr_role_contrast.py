from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_role_contrast as p


class RoleContrastTest(TestCase):
    def setUp(self):
        torch.manual_seed(2213)

    def test_exchange_changes_arm_labels_but_not_the_decision(self):
        for n in (32,128):
            axis=.003*torch.randn(4,8,n,dtype=torch.complex64)
            estimates=.05*torch.randn(4,3,2,8,n,dtype=torch.complex64)
            phases=.1*torch.randn_like(axis)
            angles=.25*torch.randn(4,2,8,n,dtype=axis.dtype)
            idx=torch.tensor([0,1,1,0])
            a,parts,overlap=p.contrast(axis,estimates,idx,angles,phases)
            b,others,other_overlap=p.contrast(axis,estimates.flip(2),1-idx,angles.flip(1),phases)
            for k in ('sum','peer','contrast','independent','combined','projection','phase','refine_phase'):
                torch.testing.assert_close(a[k],b[k])
                torch.testing.assert_close(p.rms(a[k]),p.rms(axis),atol=4e-7,rtol=1e-5)
            torch.testing.assert_close(parts,others.flip(1))
            torch.testing.assert_close(overlap,other_overlap)
            for prefix in ('natural_','only_','combined_','phase_','recomputed_'):
                torch.testing.assert_close(a[prefix+'d'],b[prefix+'g'])
            torch.testing.assert_close(a['contrast']-parts[:,0],a['natural_g'])
            torch.testing.assert_close(a['contrast']-parts[:,1],a['natural_d'])

    def test_duplicate_prediction_cancels_with_both_anchor_choices(self):
        axis=.003*torch.randn(2,8,32,dtype=torch.complex64)
        signal=torch.randn_like(axis)
        signals=signal[:,None,None].expand(-1,3,2,-1,-1)
        out,parts,alpha=p.contrast(axis,signals,torch.tensor([0,1]),signals[:,0],signal)
        torch.testing.assert_close(out['contrast'],axis,atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(parts[:,0]+parts[:,1],torch.zeros_like(axis))
        self.assertTrue(bool(((alpha>=0)&(alpha<=1)).all()))

    def test_per_arm_and_per_role_contrasts(self):
        n=4
        wave=torch.ones(n,len(p.NAMES),dtype=torch.bool)
        wave[0,p.NAMES.index('peer')]=False
        wave[1,p.NAMES.index('positive_anchor')]=False
        wave[2,p.NAMES.index('sum')]=False
        wave[2,p.NAMES.index('only_d')]=False
        idx=torch.tensor([0,1,0,1])
        ok=torch.ones(n,dtype=torch.bool)
        values=(torch.ones(n,7,dtype=torch.bool),wave,idx.flip(0),ok,ok,torch.ones(n,2),
                torch.zeros(n,10,3),idx,ok,torch.zeros(n))
        r=p.summary([values],'lora')
        self.assertEqual(r['role_effect']['delta'],1)
        self.assertEqual([q['delta'] for q in r['sum_matched']],[1,-1])
        self.assertEqual([q['delta'] for q in r['matched']],[0,1])
