import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_conditional_response as r


class ConditionalResponseTest(unittest.TestCase):
    def test_signed_rank_reverses_and_replicates_stay_together(self):
        gen=torch.Generator().manual_seed(9)
        x=torch.randn(2,64,5,generator=gen)
        y=torch.randn(2,64,generator=gen)
        models=[r.paired_ridge(x,y,2.,True)]
        a=r.estimate(models,x[0],True)
        b=r.estimate(models,-x[0],True)
        torch.testing.assert_close(a,-b)
        torch.testing.assert_close(r.estimate([r.paired_ridge(x.flip(0),y.flip(0),2.,True)],x[0],True),a)
        groups=torch.arange(960).remainder(4).repeat(4)
        groups[3001]=groups[3001]+1
        with self.assertRaisesRegex(ValueError,"duplicate draws"):
            r.fit((torch.zeros(3840,1),None,None,groups,None,None,None,None))

    def test_conditional_loss_separates_conflict_from_cooperation(self):
        v=torch.tensor([[[0.,1.,1.,0.,1.,0.,1.]]])
        reward=r.rewards(v.bool(),v)
        self.assertLess(reward[0,0,3].item(),0.)
        self.assertEqual(reward[0,0,4].item(),1.)
        self.assertEqual(reward[0,0,0].item(),0.)

    def test_dropping_donor_undoes_the_induced_filter_change(self):
        length=256
        menu=torch.zeros(2,2,len(r.ACTIONS),length,dtype=torch.complex64)
        menu[:,:,2]=.1
        menu[:,:,4]=.8
        local=torch.full((2,2,2,length),.2,dtype=torch.complex64)
        local[:,:,1]=.3
        data=dict(menu=menu,local=local,pair=menu[:,:,0],dose=torch.zeros(2,2,8),t=None,h=None)
        with patch.object(r.j,"standalone",return_value=torch.ones(2,8,32,dtype=torch.complex64)):
            waves,absent=r.withdrawals(data,torch.tensor([0,1]),torch.tensor([4,4]),{r.j.PRIMARY:None})
        self.assertFalse(absent.any())
        expected=torch.tensor([[.3,.3],[.2,.4]],dtype=waves.dtype)
        torch.testing.assert_close(waves[:,:2,0],expected)
        torch.testing.assert_close(waves[:,2:4].abs(),torch.full((2,2,length),.8))
        torch.testing.assert_close(waves[:,4:].abs(),torch.full((2,2,length),.1))

    def test_mixed_domain_parent_rejected_without_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"runs"/r.PARENT
            root.mkdir(parents=True)
            (root/"CODE_COMMIT").write_text(r.COMMIT)
            state=dict(side='lora',seed=r.s.SEED,fit=960,parent=r.s.PARENT,arms=r.s.ARMS)
            with patch.object(torch,'load',return_value=state), self.assertRaisesRegex(ValueError,"Mismatched"):
                r.load_actions(Path(tmp),'wisig')
