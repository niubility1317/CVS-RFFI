import torch

from experiments.pamf_lora_main.dura_real_gain_colored_innovation import (
    MAX_LAG,
    PrecisionAction,
    precision,
    source_lag_target,
    whiten,
)
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_uncertainty_restore.models import weighted_map


class RealLinearAction:
    def __call__(self, signal):
        return (.7 + .2j) * signal + (.13 - .09j) * signal.conj()

    def adjoint(self, signal):
        return (.7 - .2j) * signal + (.13 - .09j) * signal.conj()


def test_nonwrapped_whitening_and_normalized_precision():
    residual = torch.tensor([[1 + 1j, 2 - 1j, -1 + .5j]], dtype=torch.complex64)
    coefficient = torch.tensor([.35 - .2j], dtype=torch.complex64)
    matrix = torch.eye(3, dtype=residual.dtype)
    matrix[1, 0] = matrix[2, 1] = -coefficient[0]
    filtered = (matrix @ residual.mT).mT
    expected = (matrix.mH @ filtered.mT).mT / (1. + coefficient.abs().square())
    torch.testing.assert_close(whiten(residual, coefficient), filtered)
    torch.testing.assert_close(precision(residual, coefficient), expected)
    torch.testing.assert_close(precision(residual, coefficient * 0), residual, rtol=0, atol=0)


def test_real_normal_is_symmetric_and_positive_with_colored_precision():
    torch.manual_seed(71)
    a, b = torch.randn(2, 2, 41, dtype=torch.complex64)
    action = PrecisionAction(RealLinearAction(), torch.tensor([.25 + .4j, -.45 + .1j]))
    normal_a, normal_b = (action.adjoint(action(x)) for x in (a, b))
    torch.testing.assert_close((a.conj() * normal_b).sum(-1).real, (b.conj() * normal_a).sum(-1).real)
    assert ((a.conj() * normal_a).sum(-1).real > 0).all()


def test_two_map_paths_compute_same_waveform_and_coefficient_gradient():
    torch.manual_seed(43)
    observed, prior, initial = torch.randn(3, 2, 32, dtype=torch.complex64)
    coefficient = torch.tensor([0j, .2 - .27j], requires_grad=True)
    action = PrecisionAction(RealLinearAction(), coefficient)
    variance = torch.tensor([.18, .45])
    original = weighted_map(action, observed, prior, variance[:, None].expand_as(observed.real),
                            initial=initial, steps=2)
    innovation = action.adjoint(observed - action(initial))
    reused = reused_map(action, prior, initial, variance[:, None], innovation)
    torch.testing.assert_close(reused, original, rtol=1e-5, atol=3e-6)
    a, = torch.autograd.grad(original.abs().square().mean(), coefficient, retain_graph=True)
    b, = torch.autograd.grad(reused.abs().square().mean(), coefficient)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
    assert torch.isfinite(b).all() and b.abs().min() > 0


def test_source_lag_is_bounded_and_clean_target_is_zero():
    signal = torch.tensor([[1, 1j, -1, -1j], [1, -1j, -1, 1j], [1, 1j, -1, -1j]],
                          dtype=torch.complex64)
    expected = torch.tensor([MAX_LAG * 1j, -MAX_LAG * 1j, 0j], dtype=signal.dtype)
    torch.testing.assert_close(source_lag_target(signal, 1), expected)
