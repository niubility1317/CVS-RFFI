import torch

from experiments.pamf_lora_main.dura_real_gain_rf_moment import rf_moment_loss


def test_identical_packets_have_zero_loss_and_perturbations_have_gradient():
    torch.manual_seed(8)
    target=torch.randn(4,256,dtype=torch.complex64)
    assert rf_moment_loss(target,target).item() == 0
    output=(target*.7).detach().requires_grad_()
    loss=rf_moment_loss(output,target)
    loss.backward()
    assert loss.item() > 0
    assert torch.isfinite(output.grad).all()
    assert output.grad.abs().sum() > 0


def test_zero_packets_are_finite():
    value=torch.zeros(2,256,dtype=torch.complex64,requires_grad=True)
    loss=rf_moment_loss(value,value.detach())
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(value.grad).all()
