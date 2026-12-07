import pytest
import torch

from experiments.pamf_lora_main.r168_denoise_attribution import correction_doses, repeat_edit


@pytest.mark.parametrize("side,length,period", [("lora", 8192, 1024), ("wisig", 256, 20)])
def test_phase_aligned_repeats_reduce_error(side, length, period):
    rng = torch.Generator().manual_seed(168)
    t = torch.arange(length)
    template = torch.randn(period, dtype=torch.complex64, generator=rng)
    phase = torch.exp(.3j * t.div(period, rounding_mode="floor"))
    z = (template[t % period] * phase)[None]
    y = z + .3 * torch.randn(z.shape, dtype=z.dtype, generator=rng)
    candidate, confidence = repeat_edit(y, side)
    iq_dose, oracle_dose = correction_doses(y, candidate, confidence, z)
    assert confidence.item() > .75
    before = (y - z).abs().square().mean()
    assert (y - iq_dose * candidate - z).abs().square().mean() < before
    assert (y - oracle_dose * candidate - z).abs().square().mean() < before


@pytest.mark.parametrize("amplitude", [0., 1.])
def test_incoherent_short_packet_passes_through(amplitude):
    rng = torch.Generator().manual_seed(0)
    y = amplitude * torch.randn(4, 256, dtype=torch.complex64, generator=rng)
    candidate, confidence = repeat_edit(y, "wisig")
    iq_dose, oracle_dose = correction_doses(y, candidate, confidence, y)
    assert torch.isfinite(candidate).all()
    assert torch.isfinite(confidence).all()
    assert torch.equal(y - iq_dose * candidate, y)
    assert torch.equal(y - oracle_dose * candidate, y)


def test_oracle_dose_clips_wrong_direction_and_edit_budget():
    y = torch.ones(2, 256, dtype=torch.complex64)
    candidate = torch.stack((y[0], -y[1]))
    _, oracle_dose = correction_doses(y, candidate, torch.ones(2, 1), .25 * y)
    torch.testing.assert_close(oracle_dose[:, 0], torch.tensor([.25, 0.]))
