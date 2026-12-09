"""Check label-free metric selection inside the frozen native direction space."""

import torch

from experiments.pamf_lora_main.w24_r31_candidate_metric_oracle import SourceMetrics, detail_bands, minimize_on_span
from experiments.pamf_lora_main.w24_r31_candidate_span_oracle import build_span


def test_projected_aperture_objective_improves_at_original_dose():
    nominal = torch.zeros(1, 432, dtype=torch.complex64)
    nominal[0, 0] = 1.
    target = torch.zeros_like(nominal)
    target[0, 4] = 1.
    outside = torch.zeros_like(nominal)
    outside[0, 20] = 3.
    masked = build_span(nominal, (target,), by_chirp=False)
    center = .15 * outside
    radius = torch.tensor([1.25], dtype=torch.float64)
    origin = torch.ones_like(nominal)
    metrics = SourceMetrics(lambda data: data[:, None, :], origin, origin + target + outside, origin + nominal)
    for objective in (metrics.waveform, metrics.detail):
        fit = minimize_on_span(masked, objective, nominal, nominal, center, radius, iterations=6)
        assert objective(fit).item() < objective(nominal).item()
        assert fit.dtype == nominal.dtype
        torch.testing.assert_close(fit.norm(dim=-1), nominal.norm(dim=-1))
        torch.testing.assert_close(masked.project(fit), fit)
        assert (center + fit).norm(dim=-1).item() <= radius.item()


def test_detail_lags_do_not_cross_w24_aperture_region_boundaries():
    coordinates = torch.cat((torch.ones(384), torch.full((24,), 3.), torch.full((24,), 10.)))
    bands = detail_bands(coordinates)
    assert tuple(len(band) for band in bands) == (3, 2, 2)
    assert not any(torch.count_nonzero(value) for band in bands for value in band)
