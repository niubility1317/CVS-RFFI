from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from test_observation_gain_residual_supervision import RECIPE


@pytest.mark.parametrize("length", (256, 8192))
def test_real_projection_obeys_sign_and_bound_at_native_lengths(length):
    torch.manual_seed(61)
    residual = torch.randn(4, length, dtype=torch.complex64)
    residual[-1].zero_()
    multiplier = torch.tensor([.21, -.9, 1j, 1.], dtype=torch.complex64)
    target = multiplier[:, None] * residual
    target[-1].fill_(.5 + .5j)
    correction = probe.real_residual_projection(residual, target, torch.hann_window(128))
    expected = torch.tensor([.21, -.35, 0., 0.])[:, None] * residual
    torch.testing.assert_close(correction, expected)


class ScaledReceiveAction:
    channel = SimpleNamespace(rotation=None)

    def apply(self, wave):
        return (.9 + .2j) * wave

    def adjoint(self, wave):
        return (.9 - .2j) * wave


def test_diagnostic_keeps_matching_doses_and_restores_the_frozen_solver():
    torch.manual_seed(627)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[probe.PARENT][probe.ARM])
    model = ObservationGainRestorer(cfg["model"])
    oracle = ScaledReceiveAction()
    signal = oracle.apply(torch.randn(2, 256, dtype=torch.complex64))
    raw = signal + .25 * torch.randn_like(signal)
    with torch.no_grad():
        model.phase[-1].bias[0] = .1
        model.stage.innovation_gain.net[-1].bias.fill_(-.8)
        original = model(raw)
        readouts, metrics = probe.solver_readouts(model, raw, signal, oracle)
        assert len(readouts) == len(probe.MODES)
        assert all(wave.shape == raw.shape and wave.isfinite().all() for wave in readouts)
        torch.testing.assert_close(readouts[1], original, atol=0, rtol=0)
        torch.testing.assert_close(model(raw), original, atol=0, rtol=0)
        torch.testing.assert_close(readouts[probe.MODES.index("exact_noise")],
                                   model._restore(raw, known_noise=raw - signal).restored)
        assert not torch.allclose(readouts[probe.MODES.index("exact_noise")],
                                  readouts[probe.MODES.index("exact_action_noise")])
        for stage in (1, 2):
            learned = metrics[f"learned_stage{stage}_gain_ratio"]
            attained = metrics[f"oracle_real_capped_stage{stage}_gain_ratio"]
            assert all(a <= b + 1e-6 for a, b in zip(attained, learned, strict=True))
            assert all(metrics[f"exact_direction_equal_stage{stage}_dose_match"])
