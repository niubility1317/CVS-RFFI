from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_effect_learning as e


class EffectLearningTest(unittest.TestCase):
    def test_factorization_handles_nonadditive_actions(self):
        y=torch.randn(3,8,2,7)
        torch.testing.assert_close(e.reconstruct(e.factor(y)),y-y[...,:1])
        parallel=torch.tensor([0.,1.,1.,0.,1.,1.,0.])
        self.assertEqual(e.factor(parallel)[3].item(),-2.)
        self.assertEqual(e.factor(parallel)[4].item(),1.)

    def test_real_training_path_and_swapped_responses(self):
        torch.manual_seed(108)
        x=torch.randn(3840,18)
        z=torch.randn(3840,2,16)
        old=x[:,0]
        groups=torch.arange(960).remainder(4).repeat(4)
        hit=torch.rand(3840,2,7)>.2
        merit=hit.float()+.1*torch.randn_like(hit.float())
        gate=torch.rand(3840,2)>.25
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with patch.object(e,"STEPS",2):
                models,_=e.fit('wisig',(x,z,old,groups,hit,merit,gate,gate),"cpu")
            enabled=gate[:32,0]
            choice,arm=e.select(models,(x[:32],z[:32],old[:32],enabled),(gate[:32],gate[:32]))
            swapped,other=e.select(models,(-x[:32],z[:32].flip(1),-old[:32],enabled),
                                   (gate[:32].flip(1),gate[:32].flip(1)))
            self.assertTrue(torch.equal(choice,1-swapped))
            self.assertTrue(torch.equal(arm,other.flip(1)))
            self.assertTrue((arm[~enabled]==1).all())
        finally:
            torch.set_num_threads(old_threads)

    def test_scoring_selected_interactions_and_frozen_controls(self):
        hit=torch.zeros(4,2,7,dtype=torch.bool)
        hit[:,0,4]=True
        hit[0,0,0]=True
        hit[2,1,0]=True
        ctrl=torch.zeros(4,4,dtype=torch.bool)
        ctrl[:,0]=hit[:,0,0]
        ctrl[:,1]=hit[:,1,0]
        sel=torch.zeros(4,4,dtype=torch.long)
        arm=torch.full((4,2,3),4,dtype=torch.long)
        active=torch.ones(4,2,dtype=torch.bool)
        pane=((ctrl,hit),(sel,arm),(active,active))
        scores=e.score_view([pane,pane],"wisig")
        case=scores["routes"]["effects"]
        self.assertEqual((scores["native"],scores["frozen"]),(2,0))
        self.assertEqual(case["variants"]["effect_net"]["count"],8)
        self.assertEqual(case["analysis"]["effect_net"]["without_frame"]["delta"],8)
        self.assertEqual(case["analysis"]["effect_net"]["net_interaction"],10)
        self.assertEqual(case["analysis"]["effect_net"]["both"],8)

    def test_no_early_scoring_or_wrong_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"runs"/e.PARENT
            (p/"lora").mkdir(parents=True)
            (p/"CODE_COMMIT").write_text(e.COMMIT)
            with self.assertRaisesRegex(ValueError,"before all"):
                e.score(Path(tmp),"lora",p/"lora")
            torch.save(dict(side="wisig"),p/"lora"/"fit.pt")
            with self.assertRaisesRegex(ValueError,"Wrong source"):
                e.data_at(p,"lora","fit.pt")

    def test_ties_inherit_original_iq_order(self):
        old=torch.tensor([.75,-.75,0.,0.])
        active=torch.ones(4,2,dtype=torch.bool)
        feats=(None,None,old,active[:,0])
        score=torch.tensor([-.25,.25,0.,0.]).repeat(4,1)
        action=torch.zeros(4,4,2,7)
        with patch.object(e,"judge",return_value=(score,action)):
            sel,_=e.select({"direct":None,"effects":None},feats,(active,active),lambda:torch.tensor([1,0,1,0]))
        self.assertEqual(sel[:,:3].tolist(),[[0,0,0],[1,1,1],[1,1,1],[0,0,0]])
