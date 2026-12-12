from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_dose_equations as d


class DoseEquationTests(TestCase):
    def setUp(self):
        torch.manual_seed(2223)

    def test_masking_removes_path_even_from_conditional_inputs(self):
        x=torch.randn(3,8,4,5)
        gram=d.moments(torch.randn(3,8,4,32,dtype=torch.complex64))
        def head(x):
            return x[...,0:1]*.1+x[...,-1:]*.2,torch.ones_like(x[...,0:1])*.03
        members=[[head]*3]*4
        for key in (1,2):
            caps=[]
            for mode in (False,True):
                z=x.clone()
                m=gram.clone()
                if mode:
                    z[:,:,key]=z[:,:,key]+2.
                    m[:,:,key]*=-1
                    m[:,:,:,key]*=-1
                beta,limit=d.doses(z,m,members,d.estimate(z,members),key)
                self.assertEqual(beta[...,key].abs().amax(),0)
                caps.append((beta,limit))
            torch.testing.assert_close(caps[0],caps[1])

    def test_full_gram_recovers_regularized_projection(self):
        v=torch.randn(8,4,32,dtype=torch.complex64)
        h=d.moments(v)
        b=torch.randn(8,4)*.01
        sd=torch.rand_like(b)*.1
        answer=d.solve(b,sd,h)
        lhs=((h+torch.diag_embed(.15+3*sd))@answer[...,None]).squeeze(-1)
        torch.testing.assert_close(lhs,d.RADIUS*b)
        torch.testing.assert_close(d.solve(b,sd,torch.diag_embed(h.diagonal(dim1=-2,dim2=-1))),
                                   d.diagonal(b,sd,h))
        move=(v*answer[...,None]).sum(-2)
        gradient=d.dot(v,move[:,None])-answer*h.diagonal(dim1=-2,dim2=-1)
        torch.testing.assert_close(gradient/d.RADIUS,d.coupling(h,answer))

    def test_local_shrink_never_uses_unspent_energy(self):
        atoms=torch.randn(4,8,4,32,dtype=torch.complex64)
        width=torch.rand(4,8)*.004
        width[0]=0
        coef=torch.ones(4,3,8,4)
        coef[:,0]=.01
        limit=torch.ones(4,3,8)
        parts,cut=d.render(atoms,width,coef,limit)
        self.assertLessEqual((d.magnitude(parts.sum(-2))-width[:,None]).amax(),1e-7)
        self.assertEqual(parts[0].abs().amax(),0.)
        self.assertTrue((cut[:,0]==1.).all())
        self.assertLessEqual((d.magnitude(parts[:,0].sum(-2))-width*.2).amax(),1e-9)

    def test_reference_is_not_removed_with_new_term(self):
        for n in (32,128):
            parts=torch.randn(2,3,8,4,n,dtype=torch.complex64)*.002
            refit=torch.randn(2,3,2,8,n,dtype=parts.dtype)
            axis=torch.randn(2,8,n,dtype=parts.dtype)*.003
            table,missing=d.interventions(parts,refit,parts.sum(-2),axis,refit.unbind(2))
            self.assertFalse(missing.any())
            v=dict(zip(d.ACTIONS,table.unbind(2),strict=True))
            torch.testing.assert_close(v['natural_g']-v['no_base_and_gain'],parts[:,:,:,0])
            torch.testing.assert_close(v['full']-v['natural_g'],parts[:,:,:,2])
            torch.testing.assert_close(d.magnitude(v['matched_g']),d.magnitude(v['full']))
            torch.testing.assert_close(v['refit_d'],refit[:,:,0])
            torch.testing.assert_close(v['base_phase'],parts[:,:,:,0]+parts[:,:,:,3])

    def test_unavailable_counterfactual_keeps_intact_wave(self):
        wave=torch.randn(3,8,32,dtype=torch.complex64)
        remainder=wave.clone()
        remainder[1,2]=0
        out,missing=d.matched(remainder,wave)
        self.assertEqual(missing.tolist(),[False,True,False])
        torch.testing.assert_close(out,wave)
        with self.assertRaises(ValueError):
            d.weak.roles(None,'mixed')

    def test_sign_of_rescaling_and_endpoint_comparisons(self):
        rows=4
        base=torch.ones(rows,9,dtype=torch.bool)
        choices=torch.ones(rows,3,len(d.ACTIONS),dtype=torch.bool)
        choices[1,:,d.ACTIONS.index("matched_g")]=False
        choices[2,:,d.ACTIONS.index("endpoint_d")]=False
        choices[2,:,d.ACTIONS.index("endpoint_g")]=False
        zeros=torch.zeros(rows,dtype=torch.long)
        ok=torch.ones(rows,dtype=torch.bool)
        mc=torch.zeros(rows,3,2,dtype=torch.bool)
        e=torch.ones(rows,3,4)
        zero=torch.zeros(rows,3)
        v=d.summary([(base,choices,zeros,zeros,ok,ok,ok,e,zero,mc,zero,e,
                      torch.zeros(rows,3,3))],"wisig")['modes']['joint']
        self.assertEqual([k['delta'] for k in v['matched']],[0,1])
        self.assertEqual([k['delta'] for k in v['rescale_after_removal']],[0,-1])
        self.assertEqual([k['delta'] for k in v['whole']],[1,1])
