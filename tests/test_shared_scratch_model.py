import pytest
import torch

from experiments.pamf_lora_main.shared_scratch_model import ScratchDuraRealGain
from experiments.pamf_lora_main.shared_scratch_train import objective


def test_scratch_full_training_gradient_on_wisig_packet():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    model = ScratchDuraRealGain()
    teacher = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(512, 6)).eval().requires_grad_(False)

    def logits(value):
        return teacher(torch.view_as_real(value))

    clean = torch.randn(2, 256, dtype=torch.complex64)
    observed = clean + .2 * torch.randn_like(clean)
    loss, accepted = objective(model, logits, clean, observed)
    loss.backward()
    assert torch.isfinite(loss)
    assert 0 <= accepted <= len(clean)
    assert model.gain[-1].weight.grad.norm() > 0
    assert model.coarse.temporal.out.weight.grad.norm() > 0
    assert model.estimator.global_head.weight.grad.norm() > 0
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_packet_contract_rejects_unknown_lengths_and_real_inputs():
    model = ScratchDuraRealGain()
    for packet in (torch.randn(1, 128, dtype=torch.complex64), torch.randn(1, 256)):
        with pytest.raises(ValueError):
            model(packet)


def test_scratch_lora_forward_uses_full_packet():
    torch.set_num_threads(2)
    model = ScratchDuraRealGain().eval()
    clean = torch.randn(1, 8192, dtype=torch.complex64)
    with torch.no_grad():
        output = model(clean)
    assert output.shape == clean.shape
    assert torch.isfinite(output).all()
