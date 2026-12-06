import torch

from experiments.pamf_lora_main.receive_waveform_diagnostics import corrected_delay, reference_gain, solve_identity
from experiments.pamf_lora_main.shared_receive_waveform import SOLVE_STRENGTH, render_gain


def test_identity_analytic_cg_with_both_precisions():
    torch.manual_seed(14)
    y = torch.randn(2, 256, dtype=torch.complex128)
    error = torch.randn_like(y) * 0.15
    for w in (torch.ones_like(y.real), torch.linspace(.4, 1.6, 256).double().expand_as(y.real)):
        for x in solve_identity(y, y, w):
            torch.testing.assert_close(x, y, atol=0., rtol=0.)
        expected = torch.fft.fft(error) / (1 + SOLVE_STRENGTH * w)
        analytic, cg2, converged = solve_identity(y + error, y, w)
        torch.testing.assert_close(torch.fft.fft(analytic - y), expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(converged, analytic, atol=4e-7, rtol=4e-7)
        if torch.count_nonzero(w - 1) == 0:
            torch.testing.assert_close(cg2, analytic, atol=1e-12, rtol=1e-12)


def test_full_withdrawal_restores_clean_without_inventing_edited_regions():
    torch.manual_seed(15)
    y = torch.randn(2, 256, dtype=torch.complex64)
    q = y + torch.randn_like(y) * .03
    basis = torch.fft.fft(y - q, norm="ortho")
    old = reference_gain(basis, y - q, .5)
    expanded = reference_gain(basis, y - q, 1.)
    torch.testing.assert_close(old, torch.full_like(old, .5), rtol=0., atol=0.)
    torch.testing.assert_close(render_gain(q, basis, expanded), y, atol=2e-7, rtol=2e-7)
    advanced = corrected_delay(y)
    torch.testing.assert_close(advanced[..., :-24], y[..., 24:])
    assert torch.count_nonzero(advanced[..., -24:]) == 0
