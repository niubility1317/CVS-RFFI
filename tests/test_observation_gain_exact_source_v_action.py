import numpy as np
import pytest
import torch

from leo_practical import channel
from experiments.pamf_lora_main import observation_gain
from experiments.pamf_lora_main import observation_gain_exact_source_v_probe as replay
from experiments.pamf_lora_main.observation_gain_exact_source_v_action import (
    MODES, SOLVER_RUN, action_from_trace, panel, probe_packet, registered_modes, solver_readouts,
)


@pytest.mark.parametrize("length", [256, 8192])
@pytest.mark.parametrize("scene", ["practical_low_suburban", "practical_low_urban"])
def test_exact_action_forward_adjoint_and_inverse_on_native_samples(length, scene):
    rng = np.random.default_rng(101)
    x = (rng.standard_normal(length) + 1j * rng.standard_normal(length)).astype(np.complex64)
    if length == 8192:
        render = lambda: replay.replay_lora(x, "b200_1", 27, scene, with_action=True)
    else:
        render = lambda: replay.replay_wisig(x, 1, 2, 27, scene, channel, with_action=True)
    observed, _, clean, *trace = render()
    action, error = action_from_trace(clean, *trace)
    assert error < 2e-9
    u = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    v = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    np.testing.assert_allclose(np.vdot(action(u), v).real, np.vdot(u, action.adjoint_iq(v)).real, atol=1e-9)
    signal, _, inverse_noisy, inverse_clean, _, errors = probe_packet(x, observed, scene, render)
    assert signal.shape == inverse_noisy.shape == inverse_clean.shape == (length,)
    assert np.all(np.isfinite(errors))
    changed = observed.copy()
    changed[0] *= -1
    with pytest.raises(ValueError, match="frozen source waveform"):
        probe_packet(x, changed, scene, render)


def test_panel_is_fixed_balanced_and_keeps_physical_row_order():
    rx = np.repeat(np.arange(5), 120)
    indices = panel(rx)
    np.testing.assert_array_equal(panel(rx), indices)
    np.testing.assert_array_equal(np.bincount(rx[indices]), [24] * 5)
    assert np.all(np.diff(indices) > 0)
    with pytest.raises(ValueError, match="balanced"):
        panel(rx[:-1])


@torch.no_grad()
def test_solver_factorial_runs_both_stages_without_changing_weights(monkeypatch):
    config = dict(width=4, spectral_width=3, timing_delay=24, coarse_limit=.12, prior_limit=.24,
                  solve_strength=.7, cg_steps=2, precision=dict(bands=16, contrast=.6))
    model = observation_gain.ObservationGainRestorer(config).eval()
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    observed = torch.ones((2, 256), dtype=torch.complex64)
    noiseless = observed * .9
    action = observation_gain.ReceiveAction(fir=None, rotation=None)

    class IdentityAction:
        channel = action

        def apply(self, value):
            return value

        adjoint = apply

    applied = []
    original = observation_gain.proximal

    def record(proposal, received, action, weight, steps, precision):
        applied.append((weight, steps))
        return original(proposal, received, action, weight, steps, precision)

    monkeypatch.setattr(observation_gain, "proximal", record)
    readouts, fits = solver_readouts(model, observed, noiseless, IdentityAction())
    assert tuple(readouts) == registered_modes(SOLVER_RUN)[len(MODES):]
    assert len(fits) == 6 and all(len(value) == 2 for value in fits.values())
    assert applied == [(.7, 12)] * 8 + [(12., 2)] * 8 + [(12., 12)] * 8
    assert model.config == config
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
