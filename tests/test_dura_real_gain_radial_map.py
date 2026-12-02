import numpy as np
import pytest
import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_radial_map as radial
from experiments.pamf_lora_main import dura_real_gain_radial_map_run as run


class Identity:
    def __call__(self, wave):
        return wave

    adjoint = __call__


@pytest.mark.parametrize('length', (256, 8192))
def test_band_solve_with_known_positive_gain_and_observation_variance(length):
    spectrum = torch.full((2, radial.BANDS, length // radial.BANDS), 1 + 2j, dtype=torch.complex64)
    expected = torch.linspace(-.16, .16, radial.BANDS).expand(2, -1)
    variance = torch.tensor([.3, .1]) * SCALE**2
    residual_gain = expected * (1 + 1.02 * variance[:, None] / SCALE**2)
    residual = radial.gain_wave(spectrum, residual_gain)
    found = radial.solve_gains(Identity(), spectrum, residual, variance)
    torch.testing.assert_close(found, expected, atol=2e-6, rtol=1e-5)
    output = radial.gain_wave(spectrum, 1 + found)
    ratio = radial.band_spectrum(output) / spectrum
    torch.testing.assert_close(ratio.imag, torch.zeros_like(ratio.imag), atol=3e-7, rtol=0)
    assert (ratio.real > 0).all()


def test_real_linear_band_adjoint():
    torch.manual_seed(2)
    wave = torch.randn(4, 256, dtype=torch.complex64)
    spectrum = radial.band_spectrum(torch.randn_like(wave))
    coefficients = torch.randn(4, radial.BANDS)
    lhs = (radial.gain_wave(spectrum, coefficients).conj() * wave).real.sum(-1)
    rhs = (coefficients * radial.gain_adjoint(spectrum, wave)).sum(-1)
    torch.testing.assert_close(lhs, rhs, atol=4e-6, rtol=1e-5)


def test_source_regression_reproduces_exact_shrinkage():
    torch.manual_seed(3)
    a, b = torch.randn(2, 4, radial.BANDS, 16, dtype=torch.complex64)
    gain = torch.linspace(.1, 1., radial.BANDS)[None, :, None]
    numerator, denominator = radial.paired_statistics(a, b, gain * a, gain * b, torch.zeros_like(a))
    torch.testing.assert_close(numerator / denominator, gain.flatten())


def test_source_fit_path_weights_the_same_physical_packet():
    class Evidence:
        def evidence(self, raw):
            scale = torch.ones_like(raw.real[:, :1])
            gain = torch.full((len(raw), radial.BANDS), .1)
            return raw, raw, scale, None, None, radial.band_spectrum(raw), gain

    raw = torch.full((1, 256), 2 + 2j, dtype=torch.complex64)
    numerator, denominator = run.source_batch_statistics(Evidence(), 1.1 * raw, raw, raw)
    assert 0 < numerator[0] < denominator[0]
    assert torch.count_nonzero(numerator) == torch.count_nonzero(denominator) == 1


def test_new_n210_panel_is_fixed_and_excludes_prior_physical_positions(tmp_path):
    exclusion = tmp_path / 'runs' / run.LORA_EXCLUSION
    exclusion.parent.mkdir(parents=True)
    old = np.arange(480, dtype=np.int32)
    np.save(exclusion, old)
    runtime = {'dataset': 'lora', 'project': str(tmp_path)}
    panel = run.panel(runtime)
    assert panel == run.panel(runtime)
    ids = panel['blind_order_indices']
    assert panel['receiver'] == 'n210_2' and len(set(ids)) == len(ids) == 600
    assert min(ids) >= 480 and max(ids) < 2000
    np.save(exclusion, np.zeros_like(old))
    with pytest.raises(ValueError, match='earlier N210-2 panel'):
        run.panel(runtime)
