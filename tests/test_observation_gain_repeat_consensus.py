import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import applied_measurement_correction
from experiments.pamf_lora_main.shared_iq_restorer import periodic_innovation
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_multipeak_periodic_evidence_preserves_complex_coordinates(length):
    torch.manual_seed(184)
    wave = torch.randn(2, length, dtype=torch.complex64)
    turn = torch.polar(torch.ones(2, 1), torch.tensor([[0.3], [-0.9]]))
    aligned = periodic_innovation(wave, peaks=4)
    torch.testing.assert_close(periodic_innovation(1.7 * turn * wave, peaks=4), 1.7 * turn * aligned,
                               rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(periodic_innovation(torch.zeros_like(wave), peaks=4), torch.zeros_like(wave))
    assert not torch.equal(periodic_innovation(wave), aligned)


@torch.no_grad()
def test_same_weights_single_period_readout_reproduces_control():
    torch.manual_seed(184)
    wave = torch.randn(2, 256, dtype=torch.complex64)
    cfg = config(source.MULTIPEAK_REPEAT_RUN, "multipeak_repeat")
    control = config(source.CARRIED_NOISELESS_RUN, "carried_noiseless")
    assert cfg["optimizer"] == control["optimizer"] and cfg["loss"] == control["loss"]
    assert cfg["model"] == {**control["model"], "repeat_peaks": 4}
    model = gain.ObservationGainRestorer(cfg["model"])
    old = gain.ObservationGainRestorer(control["model"])
    model.stage.direction.weight.fill_(.015)
    model.stage.prior.weight.fill_(.02)
    old.load_state_dict(model.state_dict())
    output = model._restore(wave, capture=True)
    torch.testing.assert_close(model._restore(wave, single_repeat=True).restored, old(wave), rtol=0, atol=0)
    torch.testing.assert_close(output.stages[0].repeat_evidence, periodic_innovation(wave, peaks=4),
                               rtol=2e-5, atol=2e-5)
    assert not torch.equal(output.restored, old(wave))

@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_spectral_floor_evidence_enters_both_solves_with_same_weight_periodic_control(length):
    torch.manual_seed(187)
    recipe = config(source.SPECTRAL_FLOOR_RUN, "spectral_floor")
    control = config(source.CARRIED_RECEIVER_RUN, "carried_receiver")
    assert recipe["model"] == {**control["model"], "spectral_noise_window": 128}
    assert recipe["optimizer"] == control["optimizer"] and recipe["loss"] == control["loss"]
    model = gain.ObservationGainRestorer(recipe["model"])
    old = gain.ObservationGainRestorer(control["model"])
    model.stage.direction.weight.fill_(.02)
    old.load_state_dict(model.state_dict())
    y = torch.randn(2, length, dtype=torch.complex64)
    direction = gain.spectral_floor_evidence(y, model.spectral_noise_window)
    torch.testing.assert_close(gain.spectral_floor_evidence(y * (1.3 + .8j), model.spectral_noise_window),
                               direction * (1.3 + .8j), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(gain.spectral_floor_evidence(torch.zeros_like(y), model.spectral_noise_window),
                               torch.zeros_like(y))
    result = model._restore(y, capture=True)
    first, second = result.stages
    measurement = y - applied_measurement_correction(first)
    torch.testing.assert_close(first.spectral_evidence, direction, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(second.spectral_evidence, gain.spectral_floor_evidence(
        measurement, model.spectral_noise_window), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(result.restored, model(y), rtol=0, atol=0)
    torch.testing.assert_close(model._restore(y, periodic_noise_evidence=True).restored, old(y), rtol=0, atol=0)
    assert not torch.equal(result.restored, old(y))
