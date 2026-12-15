import unittest
from unittest.mock import patch
import torch

from predict import modes
from paired_spectral import ARMS
from paired_spectral_run import build_recipe
from intervention import Intervened
from spectral import SpectralDual


class SpectralReplicas(unittest.TestCase):
    def test_matched_seed_and_parent(self):
        for i, parent in ((1,"D10"), (2,"D20")):
            ctrl, candidate = [build_recipe(f"Z{i}{j}") for j in (1,2)]
            self.assertEqual(ctrl.SEED, 2026121561+i)
            self.assertEqual(ctrl.SEED, candidate.SEED)
            self.assertEqual(ctrl.STEPS, candidate.STEPS)
            self.assertIs(ctrl.sample, candidate.sample)
            for side in ("lora", "wisig"):
                with patch("paired_spectral_run.origin") as resolve:
                    for recipe in (ctrl, candidate):
                        recipe.parent(side)
                        resolve.assert_called_with(side, parent)
        with self.assertRaises(ValueError):
            build_recipe("Z23")

    def test_reproduced_arms_have_original_initialization(self):
        torch.set_num_threads(2)
        for row in ARMS:
            self.assertEqual(modes(row),["raw","restored"])
            recipe = build_recipe(row)
            torch.manual_seed(recipe.SEED)
            model = recipe.model(row)
            torch.manual_seed(recipe.SEED)
            baseline = Intervened("E1") if row.endswith("1") else SpectralDual("J2")
            self.assertIs(type(model),type(baseline))
            if row.endswith("2"):
                self.assertTrue(model.context.spectral.use_second)
                self.assertFalse(model.context.spectral.use_first)
            torch.testing.assert_close(model.state_dict(),baseline.state_dict())
            self.assertEqual(sum(p.numel() for p in model.parameters()),
                             374163 if row.endswith("1") else 396277)
