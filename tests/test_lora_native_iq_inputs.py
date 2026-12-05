import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

from experiments.pamf_lora_main import native_iq_inputs as inputs
from experiments.pamf_lora_main.ra_author_pl import validate_metadata, validate_train_config
from experiments.pamf_lora_main.native_iq_run import source_job_config
from experiments.pamf_lora_main import cis_comparison_train as common
from experiments.pamf_lora_main import native_iq_train as native_train
from experiments.pamf_lora_main import native_iq_sdg_b32 as sdg_b32
from experiments.pamf_lora_main import native_iq_sdg_balanced as sdg_balanced
from experiments.pamf_lora_main import native_iq_star_warm as star_warm
from experiments.star_pamf_practical.training import encode_iq


def test_sdg_receives_the_entire_normalized_complex_packet():
    values = np.arange(1, 8193, dtype=np.float32)
    packets = (values + 1j * values[::-1]).astype(np.complex64)[None, :]
    actual = inputs.iq_tensor(packets, "sdg", "cpu")
    expected = np.stack((packets.real, packets.imag), axis=1)
    expected /= np.sqrt(np.mean(np.sum(expected**2, axis=1), axis=1))[:, None, None]
    assert actual.shape == (1, 2, 8192)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("method", ["riei", "drift", "ibrff", "star_b"])
def test_other_methods_receive_historical_fourth_chirp_iq(method):
    rng = np.random.default_rng(42)
    packets = (rng.normal(size=(2, 8192)) + 1j * rng.normal(size=(2, 8192))).astype(np.complex64)
    actual = inputs.iq_tensor(packets, method, "cpu")
    cropped = packets[:, 2959:4209]
    values = resample_poly(cropped, 32, 125, axis=-1)[:, 32:288]
    expected = np.stack((values.real, values.imag), axis=1)
    expected /= np.sqrt(np.mean(np.sum(expected**2, axis=1), axis=1))[:, None, None]
    assert actual.shape == (2, 2, 256)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_star_uses_native_time_fft_encoding():
    iq = torch.ones(2, 2, 256)
    assert encode_iq(iq).shape == (2, 2, 2048)


def test_training_rejects_target_handles_and_unlabeled_truth():
    with pytest.raises(ValueError):
        validate_train_config({"target_root": "/blind"})
    with pytest.raises(ValueError):
        validate_metadata("U_s", {"rx_i": np.array([0]), "y": np.array([1])})


def test_iq_rejects_unexpected_representation():
    with pytest.raises(ValueError):
        inputs.iq_tensor(np.ones((2, 1, 52, 126), dtype=np.float32), "sdg", "cpu")


def test_training_job_never_receives_target_handle():
    runtime = {"run_id": "r", "run_root": "/run", "code_commit": "c", "source_root": "/source",
               "satellite_root": "/sat", "u_satellite_root": "/usat", "ibrff_model_root": "/ib",
               "sdg_model_root": "/sdg", "target_root": "/target"}
    train = source_job_config(runtime, "train", "sdg")
    validate_train_config(train)
    assert "target_root" not in train
    assert source_job_config(runtime, "predict", "sdg")["target_root"] == "/target"


def test_accepted_pl_produces_a_training_gradient():
    class FixedLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor([8.] + [0.] * 9))

        def forward(self, x):
            return x.mean(dim=2), self.bias.expand(len(x), -1)

    native_train.configure_common()
    model = FixedLogits()
    loss, accepted = common._pseudo(model, "sdg", torch.ones(4, 2, 8192))
    assert accepted == 4
    loss.backward()
    assert torch.isfinite(model.bias.grad).all() and model.bias.grad.abs().sum() > 0


def test_sdg_batch32_training_config_is_source_only():
    runtime = {"run_id": "r2", "run_root": "/run", "code_commit": "c", "source_root": "/source",
               "satellite_root": "/sat", "u_satellite_root": "/usat", "ibrff_model_root": "/ib",
               "sdg_model_root": "/sdg", "target_root": "/target"}
    train = sdg_b32.job_config(runtime, "train")
    validate_train_config(train)
    assert train["method"] == "sdg" and train["seed"] == 2026092702
    assert "target_root" not in train
    assert sdg_b32.job_config(runtime, "predict")["target_root"] == "/target"


def test_sdg_balanced_training_config_has_no_target_handle():
    runtime = {"run_id": "r3", "run_root": "/run", "code_commit": "c", "source_root": "/source",
               "satellite_root": "/sat", "u_satellite_root": "/usat", "ibrff_model_root": "/ib",
               "sdg_model_root": "/sdg", "target_root": "/target"}
    train = sdg_balanced.job_config(runtime, "train")
    validate_train_config(train)
    assert train["method"] == "sdg" and train["seed"] == 2026092702
    assert "target_root" not in train


def test_star_warmup_training_is_source_only():
    runtime = {"run_id": "r4", "run_root": "/run", "code_commit": "c", "source_root": "/source",
               "satellite_root": "/sat", "u_satellite_root": "/usat", "ibrff_model_root": "/ib",
               "sdg_model_root": "/sdg", "target_root": "/target"}
    train = star_warm.job_config(runtime, "train")
    validate_train_config(train)
    assert train["method"] == "star_b" and train["seed"] == 2026092702
    assert "target_root" not in train
    assert star_warm.job_config(runtime, "predict")["target_root"] == "/target"
