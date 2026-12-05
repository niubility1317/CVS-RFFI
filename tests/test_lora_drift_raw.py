"""The LoRa DRIFT paper-separation variant must keep the raw distance."""
import unittest
from unittest import mock

import torch

from baselines.drift.losses import compute_drift_loss
from experiments.pamf_lora_main import native_iq_drift_raw as run
from experiments.pamf_lora_main import native_iq_drift_raw_balanced as adjusted
from experiments.pamf_lora_main import native_iq_drift_raw_pl060 as pl060
from experiments.pamf_lora_main import native_iq_train as train
from experiments.pamf_lora_main import native_iq_models as models


class RawDriftTest(unittest.TestCase):
    def test_original_separation_and_source_pl_update(self):
        torch.manual_seed(44)
        torch.set_num_threads(1)
        model = models.build("drift", {})
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        clean = torch.randn(4, 2, 256)
        satellite = torch.randn(4, 2, 256)
        unlabeled = torch.randn(4, 2, 256)
        labels = torch.tensor([0, 1, 2, 3])
        receivers = torch.tensor([0, 0, 1, 1])
        run.common.models = models
        threshold = run.common.THRESHOLD
        run.common.THRESHOLD = 0.
        try:
            with mock.patch("baselines.drift.losses.compute_drift_loss", wraps=compute_drift_loss) as loss_fn:
                loss, accepted = run.paper_step(model, "drift", clean, None, satellite, labels,
                                                receivers, unlabeled, optimizer, None, 1, None)
            self.assertEqual(accepted, 4)
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
            self.assertFalse(loss_fn.call_args.kwargs["normalize_features_for_mse"])
            self.assertEqual(loss_fn.call_args.kwargs["mse_reduction"], "sum")
            self.assertEqual(loss_fn.call_args.kwargs["mse_cap"], 0.)
            self.assertEqual(loss_fn.call_args.kwargs["lambda_mse"], .02)
            out = loss_fn.call_args.args[0]
            parts = compute_drift_loss(out, labels, receivers, normalize_features_for_mse=False,
                                       mse_reduction="sum", mse_cap=0.)
            expected = -(out["z_tx"] - out["z_rx"]).square().sum(1).mean()
            torch.testing.assert_close(parts["loss_mse"], expected)
        finally:
            run.common.THRESHOLD = threshold

    def test_source_job_has_no_target_handle(self):
        fields = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
                  "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")
        runtime = {field: field for field in fields}
        config = run.job_config(runtime, "train")
        self.assertNotIn("target_root", config)
        self.assertEqual(config["drift_lambda_mse"], .02)
        self.assertEqual(config["drift_separation"], "raw_negative_squared_distance_sum")

    def test_balanced_variant_only_changes_separation_weight(self):
        fields = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
                  "u_satellite_root", "ibrff_model_root", "sdg_model_root")
        runtime = {field: field for field in fields}
        with mock.patch.object(run, "RUN"), mock.patch.object(run, "SEPARATION_WEIGHT"):
            adjusted.configure()
            config = run.job_config(runtime, "train")
            self.assertEqual(run.RUN, adjusted.RUN)
            self.assertEqual(config["drift_lambda_mse"], .0002)
            self.assertEqual(config["drift_lambda_center"], .01)
            self.assertEqual(config["drift_lambda_grl"], 1.)
            self.assertEqual(config["drift_separation"], "raw_negative_squared_distance_sum")

    def test_source_calibrated_pl_candidate_preserves_raw_objective(self):
        with mock.patch.object(run, "RUN"), mock.patch.object(run, "SEPARATION_WEIGHT"), \
             mock.patch.object(run, "BUDGET"), mock.patch.object(train, "THRESHOLD"), \
             mock.patch.object(run.common, "THRESHOLD"):
            pl060.configure()
            train.configure_common()
            self.assertEqual(run.RUN, pl060.RUN)
            self.assertEqual(run.SEPARATION_WEIGHT, .0002)
            self.assertEqual(run.BUDGET, (200, 32, .0001, 1))
            self.assertEqual(train.THRESHOLD, .6)
            self.assertEqual(run.common.THRESHOLD, .6)


if __name__ == "__main__":
    unittest.main()
