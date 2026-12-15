import copy
import unittest
import torch
from torch import nn
from capture_step import CapturedStep
from graph_fit import ARMS, FAMILY
from graph_fit_run import recipe
from panel import SCREEN_ARMS
from predict import modes
from fit import policy


class TrainingGraphTests(unittest.TestCase):
    def test_panel_and_arms(self):
        for arm in ARMS:
            cfg = recipe("lora",arm,training=False)
            self.assertIn(arm,SCREEN_ARMS)
            self.assertEqual(modes(arm),["raw","restored"])
            self.assertTrue(cfg.graph)
            self.assertEqual(cfg.STEPS,33200)
            self.assertEqual(cfg.SEED,2026121561+int(arm[1]))
            self.assertEqual(FAMILY[arm],"N4" if arm.endswith("1") else "N5")
        with self.assertRaises(ValueError):
            recipe("lora","N5",training=False)

    @unittest.skipUnless(torch.cuda.is_available(),"requires a CUDA device")
    def test_replay_updates_and_nonfinite(self):
        policy()
        small = nn.Sequential(nn.Linear(8,12),nn.SiLU(),nn.Linear(12,4)).cuda()
        fast = copy.deepcopy(small)
        opt = torch.optim.AdamW(small.parameters(),lr=.00032)
        fused = torch.optim.AdamW(fast.parameters(),lr=.00032,fused=True)
        def objective(x,y):
            return (fast(x)-y).square().mean(), y[:,0]>0
        x,y = torch.randn(16,8,device="cuda"),torch.randn(16,4,device="cuda")
        step = CapturedStep(fast,objective,(x,y))
        for i in range(6):
            x,y = torch.randn_like(x), torch.randn_like(y)*(i+1)
            opt.zero_grad(set_to_none=True)
            plain = (small(x)-y).square().mean()
            plain.backward()
            ref_norm = torch.nn.utils.clip_grad_norm_(small.parameters(),1.)
            actual,norm,keep = step((x,y))
            torch.testing.assert_close(plain.detach(),actual)
            torch.testing.assert_close(ref_norm,norm)
            self.assertTrue(torch.equal(keep,y[:,0]>0))
            for a,b in zip(small.parameters(),fast.parameters()):
                torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=1e-6)
            opt.step()
            fused.step()
            for a,b in zip(small.parameters(),fast.parameters()):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
        with self.assertRaises(FloatingPointError):
            step((x,torch.full_like(y,float("inf"))))
