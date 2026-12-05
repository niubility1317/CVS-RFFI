"""Source-only optimizer adjustments must preserve native model training contracts."""
import unittest

import torch

from experiments.pamf_lora_main import native_iq_ibrff_lrschedule as ib
from experiments.pamf_lora_main import native_iq_models as models
from experiments.pamf_lora_main import native_iq_riei_adamwd as riei
from experiments.pamf_lora_main import native_iq_train as train


class OptimizerAdjustmentTest(unittest.TestCase):
    def setUp(self):
        self.runtime = {name: name for name in ("run_id", "run_root", "code_commit", "source_root",
                        "satellite_root", "u_satellite_root", "ibrff_model_root", "sdg_model_root",
                        "target_root")}

    def test_riei_uses_original_two_optimizer_partition_with_mild_decay(self):
        model = models.build("riei", {})
        heads, encoder = riei.optimizers(model, "riei", 1e-4)
        self.assertIsInstance(heads, torch.optim.Adam)
        self.assertIsInstance(encoder, torch.optim.Adam)
        self.assertEqual(heads.defaults["weight_decay"], 1e-4)
        self.assertEqual(encoder.defaults["weight_decay"], 1e-4)
        self.assertEqual({id(p) for g in heads.param_groups for p in g["params"]},
                         {id(p) for p in list(model.ec.parameters()) + list(model.rc.parameters())})
        self.assertEqual({id(p) for g in encoder.param_groups for p in g["params"]},
                         {id(p) for p in model.fed.parameters()})
        self.assertNotIn("target_root", riei.job_config(self.runtime, "train"))

    def test_sdg_lora_training_default_uses_selected_author_batch(self):
        self.assertEqual(train.BUDGETS["sdg"], (200, 32, .001, 1))

    def test_ib_scheduler_keeps_original_defaults_and_accepts_fixed_new_schedule(self):
        parameter = torch.nn.Parameter(torch.ones(()))
        a = torch.optim.Adam([parameter], lr=.001)
        default = train._scheduler(a, "ibrff", {})
        self.assertEqual((default.factor, default.patience, default.min_lrs[0]), (.1, 5, 1e-6))
        b = torch.optim.Adam([parameter], lr=.001)
        config = ib.job_config(self.runtime, "train")
        selected = train._scheduler(b, "ibrff", config)
        self.assertEqual((selected.factor, selected.patience, selected.min_lrs[0]), (.5, 10, 1e-5))
        self.assertNotIn("target_root", config)
        self.assertIsNone(train._scheduler(b, "riei", config))
        for _ in range(12):
            selected.step(1.)
        self.assertEqual(b.param_groups[0]["lr"], .0005)


if __name__ == "__main__":
    unittest.main()
