from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_joint_update import config


class AppliedAction:
    channel = SimpleNamespace(rotation=None)

    def apply(self, wave):
        return (.5 + .3j) * wave + .15 * wave.conj()

    def adjoint(self, wave):
        return (.5 - .3j) * wave + .15 * wave.conj()


def test_noise_power_depends_on_nominal_variance_agc_and_applied_coefficients():
    meta = dict(added_noise_variance_reference=.04, agc_gain_db=10.)
    trace = {"operator_main": np.array([40j, 1j, 2j, 40]), "operator_image": np.array([7., .5, 1., 8.])}
    value = probe.simulator_noise_power(meta, trace, slice(1, 3))
    assert value == pytest.approx(.04 * 10 * (1 + .25 + 4 + 1) / 2)


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_simulator_parameters_only_change_the_new_paths(length):
    torch.manual_seed(147)
    raw = .031 * torch.randn(2, length, dtype=torch.complex64)
    model = gain.ObservationGainRestorer(config("calibrated")["model"]).eval()
    model.stage.prior.bias.copy_(torch.tensor([.1, -.23]))
    model.timing.net[-1].bias.fill_(4.)
    action = AppliedAction()
    meta = probe.SimulatorReceiveMetadata(action, gain.rms(raw).square() * .7)
    waves, metrics = probe.simulator_assisted_readouts(model, raw, None, meta)
    rows = dict(zip(probe.SIMULATOR_ASSISTED_MODES, waves, strict=True))
    torch.testing.assert_close(rows["learned"], model(raw), atol=0, rtol=0)
    torch.testing.assert_close(rows["off"], model._restore(raw, solve_gain_mode="off").restored, atol=0, rtol=0)
    assert all(wave.shape == raw.shape and wave.isfinite().all() for wave in rows.values())
    assert max(metrics["first_innovation_replay_error"]) < 1e-6
    assert metrics["nominal_reliability"] == pytest.approx([1 / 1.7] * len(raw))
    assert not torch.allclose(rows["native_timing"], rows["learned"])
    assert not torch.allclose(rows["native_timing"], rows["solve_only"])
    assert not torch.allclose(rows["sim_joint"], rows["sim_power_joint"])
    assert not torch.allclose(rows["sim_joint"], rows["sim_joint_off"])
    inverse = rows["sim_inverse"]
    normal_residual = action.adjoint(action.apply(inverse) - raw) + .75 * inverse
    torch.testing.assert_close(normal_residual, torch.zeros_like(inverse), atol=2e-7, rtol=0)
