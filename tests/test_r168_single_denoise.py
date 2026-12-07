import pytest
import torch

from experiments.pamf_lora_main.r168_single_denoise import SpectralSubtractor, gated
from experiments.pamf_lora_main.r168_shared_source_run import identity_action
from experiments.pamf_lora_main.r168_shared_trainable import solve
from experiments.pamf_lora_main.simulator_joint_restorer import SimulatorAction


@pytest.mark.parametrize("length", (256, 8192))
def test_learned_edit_preserves_native_length_and_cannot_amplify_fft(length):
    y = torch.randn(2, length, dtype=torch.complex64)
    net = SpectralSubtractor()
    edit = net(y)
    assert edit.shape == y.shape and edit.dtype == y.dtype
    assert (torch.fft.fft(y - edit).abs() <= torch.fft.fft(y).abs() + 1e-4).all()
    out, active = gated(y, edit, None)
    assert torch.equal(out, y) and not active.any()
    out, active = gated(y, edit, 0.)
    torch.testing.assert_close(out, y - edit)
    assert active.all()


def test_fixed_exact_inverse_propagates_gradient_to_only_learned_denoiser():
    y = torch.randn(2, 256, dtype=torch.complex64)
    z = .9 * y
    model = SpectralSubtractor()
    action = SimulatorAction.pack([identity_action(256)] * 2, y.device)
    zero = y.real.new_zeros((2, 1))
    reference = solve(z, action, zero)
    loss = (solve(y - model(y), action, zero) - reference).abs().square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.net[-1].bias.grad.abs().sum() > 0
