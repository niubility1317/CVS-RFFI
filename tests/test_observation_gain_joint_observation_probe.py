import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_joint_update import config


class IdentityAction:
    def apply(self, wave):
        return wave

    def adjoint(self, wave):
        return wave


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_joint_observation_interventions_are_real_and_match_writeback(length):
    torch.manual_seed(146)
    model = gain.ObservationGainRestorer(config("calibrated")["model"]).eval()
    model.stage.prior.bias.copy_(torch.tensor([.11, -.21]))
    model.phase[-1].bias[0] = .28
    raw = .03 * torch.randn(2, length, dtype=torch.complex64)
    clean = .9 * raw + .01 * torch.randn_like(raw)
    waves, metrics = probe.joint_observation_readouts(model, raw, clean, probe.PriorReference(clean, IdentityAction()))
    by_mode = dict(zip(probe.JOINT_OBSERVATION_MODES, waves, strict=True))
    learned = model._restore(raw, capture=True)
    torch.testing.assert_close(by_mode["learned"], learned.restored, atol=0, rtol=0)
    torch.testing.assert_close(by_mode["first_solved"], learned.timing.apply(learned.stages[0].trajectory[2]),
                               atol=0, rtol=0)
    torch.testing.assert_close(by_mode["off"], model._restore(raw, solve_gain_mode="off").restored, atol=0, rtol=0)
    assert all(wave.shape == raw.shape and wave.isfinite().all() for wave in waves)
    assert max(metrics["native_action_replay_error"]) < 1e-7
    assert max(metrics["aligned_action_replay_error"]) < 1e-7
    for mode in ("noise_free_equal", "consistent_equal", "exact_action_equal", "target_equal"):
        assert all(metrics[f"{mode}_dose_match"])
        assert not any(metrics[f"{mode}_fallback_dose_count"])
        assert not torch.allclose(by_mode["learned"], by_mode[mode])
    assert not torch.allclose(by_mode["consistent_equal"], by_mode["consistent_full"])
    assert all(value > 0. for value in metrics["operator_mismatch_term_shift"])
