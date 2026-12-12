from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_probe_opportunity as probe
from experiments.pamf_lora_main import pawr_shape_opportunity as shape


class OpportunityTests(TestCase):
    def test_do_not_count_switchable_sign_gains_twice(self):
        current = torch.zeros(6, 9, dtype=torch.bool)
        alternative = torch.zeros_like(current)
        current[0, 1] = current[1, 3] = current[4, 0] = True
        alternative[1, 0] = alternative[2, 0] = alternative[3, 5] = True
        out = probe.opportunities(current, alternative)
        self.assertEqual(out["either_signed"], 5)
        self.assertEqual(out["swap_gains"], 2)
        self.assertEqual(out["swap_costs"], 1)
        self.assertEqual(out["gains"], dict(same_sign_only=1, switch_only=1, either=1, switch_and_sign=1))
        self.assertEqual(out["both_missed"]["pair_required"], 1)
        # Hold the first reference choice fixed even when it is G.
        hits = torch.stack((current, alternative), 1)
        check = probe.replay(torch.stack((hits, hits.flip(1))), torch.ones(6, dtype=torch.long))
        self.assertEqual(check["initial"], 1)
        self.assertEqual(check["repeat_cost"], 1)

    def test_escape_requires_both_across_all_available_models(self):
        fixed = torch.zeros((7, 4), dtype=torch.bool)
        fixed[5, 1] = fixed[6, 2] = True
        actions = {k: torch.zeros((7, 2), dtype=torch.bool) for k in (
            "reference", "shared", "only_d", "only_g", "natural_d", "natural_g", "no_shared", "full")}
        actions["full"][:, 0] = True
        actions["shared"][0, 1] = True
        actions["natural_g"][1, 1] = True
        actions["natural_d"][2, 1] = True
        actions["only_d"][3, 0] = actions["only_g"][3, 1] = True
        out = shape.subsets(fixed, actions, ["a", "b"], "lora")
        self.assertEqual(out["extra_partition"], dict(common=1, d_single_only=1, g_single_only=1,
                                                      either_single=1, joint_required=1))
        self.assertEqual(out["extra_full"], 5)
        self.assertEqual(out["full_joint_required"], 3)
