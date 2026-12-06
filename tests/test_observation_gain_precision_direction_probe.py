from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_precision_gain import recipe


@pytest.mark.parametrize("length", (256, 8192))
def test_known_template_uses_current_estimated_noise_and_same_weighted_dose(length):
    torch.manual_seed(135)
    model = gain.ObservationGainRestorer(recipe("directional")["model"]).eval()
    raw = .023 * torch.randn(2, length, dtype=torch.complex64)
    truth = .009 * torch.randn_like(raw)
    with torch.no_grad():
        model.phase[-1].bias[0] = .2
        model.stage.direction.bias.fill_(.2)
        with patch.object(gain, "remaining_precision", wraps=gain.remaining_precision) as geometry:
            exact = probe.fixed_precision_direction(model, raw, truth, known=True, fraction=.7)
        assert geometry.call_count == 2
        for s, step in zip(exact.stages, geometry.call_args_list, strict=True):
            torch.testing.assert_close(step.args[2], (truth - s.noise) / gain.rms(raw), atol=5e-7, rtol=1e-4)
            torch.testing.assert_close(s.precision_gain.fraction, torch.full((2, 1), .7))
        estimated = probe.fixed_precision_direction(model, raw, truth, known=False, fraction=.7)
        for s in estimated.stages:
            torch.testing.assert_close(s.precision_gain.fraction, torch.full((2, 1), .7))
        assert not torch.allclose(exact.stages[1].trajectory[0], estimated.stages[1].trajectory[0])
        waves, facts = probe.precision_direction_readouts(model, raw, raw - truth, None)
        assert len(waves) == len(probe.PRECISION_DIRECTION_MODES)
        assert all(facts["exact_low_stage1_dose_match"])
        assert all(facts["estimated_high_stage2_dose_match"])
        torch.testing.assert_close(waves[1], model(raw), rtol=0, atol=0)


def test_vanishing_nuisance_leaves_original_precision_active():
    torch.manual_seed(3)
    model = gain.ObservationGainRestorer(recipe("directional")["model"]).eval()
    raw = torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .1
        exact = probe.fixed_precision_direction(model, raw, torch.zeros_like(raw), known=True, fraction=.7)
        off = model._restore(raw, solve_gain_mode="off")
        torch.testing.assert_close(exact.restored, off.restored, rtol=0, atol=0)
        assert all(not s.precision_gain.fraction.any() for s in exact.stages)


def test_equal_dose_comparison_scores_only_common_matches():
    rx = np.array([1, 1, 2, 2])
    cells = [np.array([0, 1]), np.array([2, 3])]
    mask_a, mask_b = np.array([True, True, False, False]), np.array([True, False, True, False])
    a, b = np.array([True, False, False, True]), np.array([False, True, True, False])
    rng = np.random.default_rng(5)
    pair = probe.matched_precision_dose(a, b, mask_a, mask_b, rx, cells, rng, 32)
    assert pair["n"] == 1 and pair["rx_n"] == {"1": 1, "2": 0}
    assert (pair["repaired"], pair["harmed"], pair["ci95_pp"]) == (1, 0, [100., 100.])
    empty = probe.matched_precision_dose(a, b, ~mask_b, mask_b, rx, cells, rng, 32)
    assert empty == {"n": 0, "rx_n": {"1": 0, "2": 0}}
