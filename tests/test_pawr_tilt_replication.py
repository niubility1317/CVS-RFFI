from unittest import TestCase
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_tilt_replication as a


class TiltReplicationTest(TestCase):
    def test_block_overlap(self):
        bank=dict(physical_u_rows=torch.arange(7000))
        pieces=[(bank,torch.arange(450)+i*450,i) for i in range(12)]
        groups=[(bank,torch.arange(450)+i*450) for i in (12,13)]
        with patch.object(a.weak,'roles',return_value=(None,groups)), \
                patch.object(a.u,'held_groups',return_value=(pieces[:6],pieces[6:])):
            self.assertEqual(len(a.panels(None,'lora')),2)
            groups[1]=(bank,torch.arange(450))
            with self.assertRaisesRegex(ValueError,'overlap'):
                a.panels(None,'lora')

    def test_views_aggregated_per_physical_packet(self):
        ok=torch.eye(6,dtype=torch.bool)
        x=a.compare(ok,ok.flip(0))
        self.assertEqual(x['hist'][6],6)
        self.assertEqual((x['recover'],x['harm'],x['delta']),(6,6,0))
        z=a.compare(torch.ones_like(ok),torch.zeros_like(ok))
        self.assertEqual(z['hist'][12],6)

    def test_against_frozen_parent_interventions(self):
        g=torch.Generator().manual_seed(52)
        base=[]
        selected=[]
        for k in range(2):
            ctr=torch.rand(28,6,generator=g)>.5
            idx=torch.randint(2,(28,),generator=g)
            waves=torch.rand(28,19,generator=g)>.5
            tags=[torch.rand(28,generator=g)>.2 for _ in range(4)]
            base.append((ctr,idx,waves,*tags))
            selected.append((ctr[:,[0,1,3,5]],idx,waves[:,list(a.SLOTS)],*tags))
        for side in ('wisig','lora'):
            old=a.t.report(base,side)
            v=a.report(selected,side)
            for key in ('native','pawr','prior','guard','unmatched','usage'):
                self.assertEqual(old[key],v[key])
            for key in ('natural','matched','whole','donor'):
                for orig,new in zip(old['drops']['negative'][key],v[key],strict=True):
                    for name in ('delta','recover','harm'):
                        self.assertEqual(orig[name],new[name])
                    self.assertEqual(orig['hist'],new['hist'][4:9])
