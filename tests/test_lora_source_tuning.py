"""Source-guided adjustments preserve core models and ordinary PL."""
from unittest import mock

import torch

from experiments.pamf_lora_main import native_iq_drift_pl025 as drift
from experiments.pamf_lora_main import native_iq_drift_raw as raw
from experiments.pamf_lora_main import native_iq_drift_lr2 as drift_lr2
from experiments.pamf_lora_main import native_iq_ibrff_adamwd as ib
from experiments.pamf_lora_main import native_iq_riei_cosine as riei
from experiments.pamf_lora_main import native_iq_train as train


def runtime():
    fields = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
              "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")
    return {key: key for key in fields}


def test_riei_cosine_schedule_and_source_boundary():
    assert abs(train._riei_epoch_lr(1e-4, 1, 200, .1) - 1e-4) < 1e-12
    assert abs(train._riei_epoch_lr(1e-4, 200, 200, .1) - 1e-5) < 1e-12
    assert 1e-5 < train._riei_epoch_lr(1e-4, 100, 200, .1) < 1e-4
    config = riei.job_config(runtime(), "train")
    assert config["riei_cosine_schedule"] is True
    assert config["riei_adam_weight_decay"] == 1e-4
    assert "target_root" not in config


def test_ibrff_optimizer_and_original_schedule():
    model = torch.nn.Linear(4, 10)
    optimizer, encoder = ib.optimizers(model, "ibrff", .001)
    assert encoder is None and optimizer.defaults["weight_decay"] == 1e-4
    config = ib.job_config(runtime(), "train")
    scheduler = train._scheduler(optimizer, "ibrff", config)
    assert (scheduler.factor, scheduler.patience, scheduler.min_lrs[0]) == (.5, 10, 1e-5)
    assert "target_root" not in config


def test_drift_pl_weight_changes_only_ordinary_pl_contribution():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, x):
            return {"p": self.p}
    def evaluate(weight):
        model = Tiny()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        z = model.p * 0.
        parts = {key: z for key in ("loss_ce_tx", "loss_ce_rx", "loss_grl", "loss_center",
                                    "loss_mse", "z_tx_norm", "z_rx_norm")}
        parts["loss"] = z + 2.
        iq = torch.zeros(4, 2, 256)
        labels = torch.zeros(4, dtype=torch.long)
        with mock.patch.object(raw, "PL_WEIGHT", weight), mock.patch.object(raw, "_component_batches", 0), \
             mock.patch.object(raw, "_component_sums", {}), \
             mock.patch("baselines.drift.losses.compute_drift_loss", return_value=parts), \
             mock.patch.object(raw.models, "identity", return_value=torch.zeros(4, 10)+z), \
             mock.patch.object(raw.common, "_pseudo", return_value=(z+4., 1)):
            value, accepted = raw.paper_step(model, "drift", iq, None, iq, labels, labels,
                                             iq, opt, None, 1, None)
        assert accepted == 1
        return value
    assert abs((evaluate(1.) - evaluate(.25)) - 3.) < 1e-5
    with mock.patch.object(raw, "RUN"), mock.patch.object(raw, "BUDGET"), \
         mock.patch.object(raw, "SEPARATION_WEIGHT"), mock.patch.object(raw, "PL_WEIGHT"), \
         mock.patch.object(train, "THRESHOLD"):
        drift.configure()
        config = raw.job_config(runtime(), "train")
        assert config["drift_lambda_mse"] == .0002
        assert config["drift_pl_weight"] == .25
        assert train.THRESHOLD == .6
        assert "target_root" not in config


def test_drift_faster_lr_keeps_core_and_pl_configuration():
    with mock.patch.object(raw, "RUN"), mock.patch.object(raw, "BUDGET"), \
         mock.patch.object(raw, "SEPARATION_WEIGHT"), mock.patch.object(raw, "PL_WEIGHT"), \
         mock.patch.object(train, "THRESHOLD"):
        drift_lr2.configure()
        config = raw.job_config(runtime(), "train")
        assert raw.RUN == drift_lr2.RUN
        assert raw.BUDGET == (200, 32, .0002, 1)
        assert config["drift_lambda_mse"] == .0002
        assert config["drift_pl_weight"] == .25
        assert train.THRESHOLD == .6
        assert "target_root" not in config


def test_riei_moderate_decay_preserves_two_optimizer_partitions():
    from experiments.pamf_lora_main import native_iq_models as models
    from experiments.pamf_lora_main import native_iq_riei_adamwd5e4 as candidate

    model = models.build("riei", {})
    heads, encoder = candidate.optimizers(model, "riei", 1e-4)
    assert heads.defaults["weight_decay"] == encoder.defaults["weight_decay"] == 5e-4
    assert {id(p) for g in heads.param_groups for p in g["params"]} == {id(p) for p in list(model.ec.parameters()) + list(model.rc.parameters())}
    assert {id(p) for g in encoder.param_groups for p in g["params"]} == {id(p) for p in model.fed.parameters()}
    config = candidate.job_config(runtime(), "train")
    assert config["riei_adam_weight_decay"] == 5e-4
    assert "target_root" not in config
    with mock.patch.object(raw, "RUN"), mock.patch.object(raw, "METHOD"), \
         mock.patch.object(raw, "BUDGET"), mock.patch.object(raw, "job_config"), \
         mock.patch.object(raw, "smoke"), mock.patch.object(raw, "paper_step"), \
         mock.patch.object(train, "_optimizers"):
        candidate.configure()
        assert raw.RUN == candidate.RUN
        assert raw.BUDGET == (100, 32, 1e-4, 1)
        assert train._optimizers is candidate.optimizers


def test_drift_receiver_weight_scales_only_receiver_ce():
    from experiments.pamf_lora_main import native_iq_drift_rxce05 as candidate

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, x):
            return {"p": self.p}

    def evaluate(weight):
        model = Tiny()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        z = model.p * 0.
        parts = {key: z for key in ("loss_ce_tx", "loss_grl", "loss_center",
                                    "loss_mse", "z_tx_norm", "z_rx_norm")}
        parts["loss_ce_rx"] = z + 2.
        parts["loss"] = z + 4.
        iq = torch.zeros(4, 2, 256)
        labels = torch.zeros(4, dtype=torch.long)
        with mock.patch.object(raw, "RX_CE_WEIGHT", weight), \
             mock.patch.object(raw, "_component_batches", 0), \
             mock.patch.object(raw, "_component_sums", {}), \
             mock.patch("baselines.drift.losses.compute_drift_loss", return_value=parts), \
             mock.patch.object(raw.models, "identity", return_value=torch.zeros(4, 10)+z):
            value, accepted = raw.paper_step(model, "drift", iq, None, iq, labels, labels,
                                             None, opt, None, 1, None)
        assert accepted == 0
        return value

    assert abs((evaluate(1.) - evaluate(.5)) - 1.) < 1e-5
    with mock.patch.object(raw, "RUN"), mock.patch.object(raw, "BUDGET"), \
         mock.patch.object(raw, "SEPARATION_WEIGHT"), mock.patch.object(raw, "PL_WEIGHT"), \
         mock.patch.object(raw, "RX_CE_WEIGHT"), mock.patch.object(train, "THRESHOLD"):
        candidate.configure()
        config = raw.job_config(runtime(), "train")
        assert raw.BUDGET == (200, 32, .0001, 1)
        assert config["drift_rx_ce_weight"] == .5
        assert config["drift_lambda_mse"] == .0002
        assert config["drift_lambda_grl"] == 1.
        assert config["drift_lambda_center"] == .01
        assert config["drift_pl_weight"] == .25
        assert train.THRESHOLD == .6
        assert "target_root" not in config
