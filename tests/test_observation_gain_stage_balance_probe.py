import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_canonical_prior import recipe


@pytest.mark.parametrize("length", (256, 8192))
def test_first_cg_and_live_second_prior_have_their_registered_doses(length):
    torch.manual_seed(139)
    model = gain.ObservationGainRestorer(recipe("canonical_prior")["model"]).eval()
    raw = .038 * torch.randn(2, length, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .2
        model.stage.prior.bias.fill_(.19)
        baseline = model._restore(raw, capture=True)
        off = model._restore(raw, solve_gain_mode="off").restored
        waves, stats = probe.stage_balance_readouts(model, raw, None, None)
        adjusted, _, _ = probe.balanced_stage_restore(model, raw, .5, .5)
        full, _, _ = probe.balanced_stage_restore(model, raw, 1., 1.)
    assert len(waves) == len(probe.STAGE_BALANCE_MODES)
    torch.testing.assert_close(waves[1], baseline.restored, rtol=0, atol=0)
    torch.testing.assert_close(waves[2], off, rtol=0, atol=0)
    torch.testing.assert_close(full.restored, baseline.restored, rtol=0, atol=0)
    for mode in probe.STAGE_BALANCE_ARMS:
        for key in ("first_step", "second_prior"):
            assert all(stats[f"{mode}_{key}_dose_match"])
    assert min(stats["half_both_accepted_first_step_rms"]) > .005
    assert min(stats["half_both_accepted_second_prior_rms"]) > .005
    assert min(stats["half_both_second_innovation_change_rms"]) > .005
    assert not torch.allclose(adjusted.stages[1].trajectory[0], baseline.stages[1].trajectory[0])
    assert not torch.allclose(waves[-1], waves[-2])
