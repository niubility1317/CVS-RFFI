import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_joint_update import config


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_early_and_late_target_edits_match_and_second_solver_consumes_modified_state(length):
    torch.manual_seed(149)
    raw = .027 * torch.randn(2, length, dtype=torch.complex64)
    clean = .8 * raw + .011 * torch.randn_like(raw)
    model = gain.ObservationGainRestorer(config("calibrated")["model"]).eval()
    model.stage.prior.bias.copy_(torch.tensor([.21, -.17]))
    model.timing.net[-1].bias.fill_(4.)
    baseline = model._restore(raw, capture=True)

    waves, metrics = probe.early_reference_readouts(model, raw, None, probe.PriorReference(clean, None, clean))
    result = dict(zip(probe.EARLY_REFERENCE_MODES, waves, strict=True))
    assert all(wave.shape == raw.shape and wave.isfinite().all() for wave in waves)
    assert all(metrics["equal_dose_match"])
    assert all(metrics["equal_vector_dose_match"])
    assert all(dose > 0 for dose in metrics["equal_edit"])
    assert all(step > 0 for step in metrics["early_real_second_step"])
    torch.testing.assert_close(result["native_clean"], clean, atol=0, rtol=0)
    torch.testing.assert_close(result["learned"], baseline.restored, atol=0, rtol=0)
    torch.testing.assert_close(result["coarse"], baseline.timing.apply(baseline.coarse), atol=0, rtol=0)
    assert not torch.allclose(result["early_equal"], result["early_equal_final"])
    assert not torch.allclose(result["early_equal"], result["late_equal"])
    torch.testing.assert_close(result["early_equal"] - result["coarse"],
                               result["late_equal"] - result["first_solved"], atol=2e-7, rtol=1e-4)
    target = probe.align_shape(clean, baseline.coarse)
    torch.testing.assert_close(result["early_half"], baseline.timing.apply((baseline.coarse + target) * .5))
