import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_joint_update import config


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_reference_factorial_changes_only_the_registered_coordinate_factors(length):
    torch.manual_seed(150)
    raw = .028 * torch.randn(2, length, dtype=torch.complex64)
    clean = (.84 + .33j) * raw + .008 * torch.randn_like(raw)
    model = gain.ObservationGainRestorer(config("calibrated")["model"]).eval()
    model.timing.net[-1].bias.fill_(4.)
    baseline = model._restore(raw, capture=True)
    reference = probe.PriorReference(clean, None, clean)
    readouts, metrics = probe.reference_coordinate_readouts(model, raw, None, reference)
    result = dict(zip(probe.REFERENCE_COORDINATE_MODES, readouts, strict=True))
    torch.testing.assert_close(result["canonical"], clean, atol=0, rtol=0)
    torch.testing.assert_close(result["learned_latent"], baseline.stages[-1].trajectory[2], atol=0, rtol=0)
    torch.testing.assert_close(result["phase_only"].abs(), clean.abs())
    torch.testing.assert_close(result["timing_only"], baseline.timing.apply(clean), atol=0, rtol=0)
    torch.testing.assert_close(result["rms_timing"], baseline.timing.apply(result["rms_only"]), atol=0, rtol=0)
    torch.testing.assert_close(result["full_reference"], baseline.timing.apply(result["phase_rms"]), atol=0, rtol=0)
    early, _ = probe.early_reference_readouts(model, raw, None, reference)
    torch.testing.assert_close(result["full_reference"], early[probe.EARLY_REFERENCE_MODES.index("full_timed_reference")],
                               atol=0, rtol=0)
    assert all(metrics["timing_active_dose_count"])
    assert not torch.allclose(result["timing_only"], result["canonical"])
