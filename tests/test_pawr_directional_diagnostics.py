from unittest import TestCase

import torch

from experiments.pamf_lora_main.pawr_directional_diagnostics import diagnostics


class DiagnosticTest(TestCase):
    def test_strictly_joint_improvement_and_repeat_harm(self):
        hit=torch.zeros(3,1,2,3,6,dtype=torch.bool)
        hit[:2,0,0,1,4]=True
        hit[2,0,0,0,0]=True
        hit[:,0,1,2,1]=True
        z=diagnostics(hit)
        self.assertEqual(z["only_joint"],2)
        self.assertEqual(z["all"],6)
        self.assertEqual(z["one_action"],3)
        self.assertEqual(z["one_per_packet"],5)
        self.assertEqual(z["repetition"]["both"],dict(opportunities=4,gain_again=2,now_harm=2,no_change=0))

    def test_both_opposite_signs_and_shared_opportunities(self):
        hit=torch.zeros(2,2,1,3,6,dtype=torch.bool)
        hit[0,0,0,0,4]=True
        hit[1,0,0,0,5]=True
        hit[:,1,0,0,4:]=True
        v=diagnostics(hit)
        z=v["signed"][0]
        self.assertEqual((z["positive_only"],z["negative_only"],z["either"]),(1,1,2))
        self.assertEqual((v["only_joint"],z["exclusive"]),(4,4))
        self.assertEqual(v["repetition"]["both"]["gain_again"],4)
        self.assertEqual(v["repetition"]["both"]["no_change"],2)
