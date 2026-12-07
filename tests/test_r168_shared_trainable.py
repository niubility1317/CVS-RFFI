import pytest
import torch

from experiments.pamf_lora_main.r168_shared_trainable import ReceiveAction, SharedRestorer, solve


@pytest.mark.parametrize("length", (256, 8192))
def test_shared_operator_real_adjoint_and_normal_equation_gradient(length):
    torch.manual_seed(31)
    model = SharedRestorer()
    x = torch.randn(1, length, dtype=torch.complex64)
    v = torch.randn_like(x)
    estimate = model.estimate(x)
    action = estimate.action
    left = (action.apply(x).conj() * v).real.sum()
    right = (x.conj() * action.adjoint(v)).real.sum()
    torch.testing.assert_close(left, right, rtol=3e-5, atol=8e-5)
    result = solve(estimate.observation, action, estimate.variance)
    assert result.shape == x.shape and torch.isfinite(result).all()
    (result - v).abs().square().mean().backward()
    for head in (model.context[-1], model.local, model.disturbance[-1]):
        assert head.weight.grad.isfinite().all() and torch.count_nonzero(head.weight.grad)


def test_interpolation_models_boundary_without_wrapping_packet():
    n = 256
    signal = torch.zeros(1, n, dtype=torch.complex64)
    signal[0, 1] = 3
    signal[0, -1] = 7
    gains = torch.ones(1, 1, n, dtype=signal.dtype)
    shift = torch.ones(1, 1, n)
    zero, one = torch.zeros(1, 1), torch.ones(1, 1)
    result = ReceiveAction.compile(shift, gains, 0*gains, zero, zero).apply(signal)
    torch.testing.assert_close(result[0, 0], signal.new_zeros(()), atol=1e-6, rtol=0.)
    result = ReceiveAction.compile(shift, gains, 0*gains, zero, one).apply(signal)
    torch.testing.assert_close(result[0, 0], signal[0, 1], atol=1e-6, rtol=0.)
