import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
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
