from pathlib import Path
import tempfile
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_continuous_margins as m


class MarginsTest(TestCase):
    def test_calibration_and_prediction(self):
        torch.manual_seed(32)
        x=torch.randn(3840,15)
        flags=torch.rand(3840,18)>.2
        merit=flags.float()+.15*torch.randn(3840,18).tanh()
        roles=torch.arange(960).remainder(4).repeat(4)
        allow=torch.ones(3840,dtype=torch.bool)
        cache=(x,flags,merit,roles,allow)
        legacy=m.d.fit(cache)[0]
        members=m.fit(cache)
        self.assertTrue(all(z[1].shape[0]==2880 for z in members))
        data=torch.randn(37,15)
        choices=m.choices(data,legacy,members)
        self.assertTrue(torch.equal(choices[:,0],m.d.select(data,legacy)[:,3]))
        self.assertTrue((choices[:,:-1]%6>=4).all())
        self.assertTrue((choices[:,5]<6).all())
        roles[-1]=0
        with self.assertRaisesRegex(ValueError,'960'):
            m.fit(cache)

    def test_continuous_labels_retain_zero_reference(self):
        hit=torch.ones(4,18,dtype=torch.bool)
        v=hit.float()+.12
        test=m.targets(hit,v,torch.ones(4,dtype=torch.bool))
        self.assertEqual(float(test.abs().sum()),0.)
        v[:,4]=2.
        with self.assertRaisesRegex(ValueError,'encoding'):
            m.targets(hit,v,torch.ones(4,dtype=torch.bool))

    def test_signed_counterfactual_mapping(self):
        index=torch.tensor([0,1,0,1,1,0])
        chosen=torch.tensor([4,5,10,11,16,17])[:,None].expand(-1,len(m.POLICIES))
        hit=torch.zeros(6,18,dtype=torch.bool)
        hit.scatter_(1,chosen[:,:1],True)
        keep=torch.ones(6,dtype=torch.bool)
        v=m.report([(torch.ones(6,5,dtype=torch.bool),index,hit,chosen,keep,keep)],"wisig")["variants"][m.PRIMARY]
        self.assertEqual([c["delta"] for c in v["learned"]],[6,6])
        self.assertEqual(v["exclusive"],6)

    def test_cross_domain_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'lora'
            parent.mkdir()
            torch.save(dict(side='wisig'),parent/'input.pt')
            with self.assertRaisesRegex(ValueError,'side'):
                m.read(Path(tmp),'lora','input.pt')
