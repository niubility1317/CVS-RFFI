from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_repeated_risk as r


class RepeatedRiskTest(TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(2)
        x=torch.randn(3840,12,generator=gen)
        groups=torch.arange(960).remainder(4).repeat(4)
        value=torch.rand(3840,2,7,generator=gen)
        self.values=(x,None,None,groups,value>.4,value,None,None)

    def test_bad_physical_fold(self):
        self.values[3][-1]=0
        with self.assertRaisesRegex(ValueError,"balanced"):
            r.fit(self.values)

    def test_exchange_symmetry_and_low_disturbance(self):
        before=r.fit(self.values)
        x,_,_,groups,hit,value,_,_=self.values
        after=r.fit((-x,None,None,groups,hit.flip(1),value.flip(1),None,None))
        for key in before:
            torch.testing.assert_close(r.r.estimate(before[key],x,True),
                                      -r.r.estimate(after[key],-x,True))
        data=dict(route_features=x[:9],old_score=x[:9,0],eligible=torch.arange(9)>2,
                  pair=torch.randn(9,2,256,dtype=torch.complex64))
        models=dict(route=before['mean'])
        ids=r.routes(data,models,before)
        self.assertTrue((ids[:3]==ids[:3,:1]).all())
        data.update(route_features=-x[:9],old_score=-x[:9,0],pair=data['pair'].flip(1))
        self.assertTrue(torch.equal(r.routes(data,models,before),1-ids))

    def test_risk_accounts_for_second_draw_under_equal_means(self):
        x,_,_,groups,_,value,_,_=self.values
        x=torch.ones_like(x)
        value[:1920,0,2]=.75
        value[1920:,0,2]=.25
        value[:,1,2]=.5
        models=r.fit((x,None,None,groups,value>.4,value,None,None))
        self.assertTrue((r.r.estimate(models['worst'],x[:2],True)<0).all())
        self.assertTrue((r.r.estimate(models['mean'],x[:2],True)==0).all())
