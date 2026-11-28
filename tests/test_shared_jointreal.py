import torch

from experiments.pamf_lora_main import shared_fullfusion_run as base
from experiments.pamf_lora_main import shared_fullfusion_target as full
from experiments.pamf_lora_main import shared_jointreal_target as pilot


def test_real_gain_gradient_is_opt_in_and_preserves_normalization():
    class Gain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.1))
        def forward(self, z):
            return z * self.weight

    gain = Gain()
    received = torch.tensor([[1 + 2j, 3 - 1j]], dtype=torch.complex64)
    r17 = lambda y: (y, None)
    model = lambda y, real, physical, action: real
    output, _, _ = base.restore(received, r17, gain, model, train_real=True)
    output.real.sum().backward()
    assert gain.weight.grad is not None and gain.weight.grad.abs() > 0
    torch.testing.assert_close(output, received * gain.weight)
    fixed, _, _ = base.restore(received, r17, gain, model)
    assert not fixed.requires_grad


def test_target_binds_separate_trainable_real_branch():
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT and full.candidate is pilot.candidate
        assert full.candidate.TRAIN_REAL and full.candidate.TRAIN_ACTION
