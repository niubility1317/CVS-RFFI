import torch

from experiments.pamf_lora_main.dura_real_gain_physical_gate import PhysicalPacketGate


def test_gate_starts_as_equal_mixture_and_remains_differentiable():
    torch.manual_seed(12)
    observed = torch.randn(4, 256, dtype=torch.complex64)
    dura = observed + .2 * torch.randn_like(observed)
    r17 = observed + .1 * torch.randn_like(observed)
    gate = PhysicalPacketGate()
    output, weight = gate(observed, dura, r17, lambda x: x)
    torch.testing.assert_close(output, .5 * (dura + r17), rtol=0, atol=1e-6)
    torch.testing.assert_close(weight, torch.full_like(weight, .5))
    output.abs().square().mean().backward()
    assert torch.isfinite(gate.net[-1].weight.grad).all()
    assert gate.net[-1].weight.grad.norm() > 0


def test_gate_is_invariant_to_common_carrier_phase():
    torch.manual_seed(13)
    observed = torch.randn(3, 256, dtype=torch.complex64)
    dura = observed + .1 * torch.randn_like(observed)
    r17 = observed + .2 * torch.randn_like(observed)
    gate = PhysicalPacketGate()
    with torch.no_grad():
        gate.net[-1].weight.normal_()
    phase = torch.exp(torch.tensor(0.73j))
    first, weight = gate(observed, dura, r17, lambda x: x)
    second, rotated_weight = gate(phase * observed, phase * dura, phase * r17, lambda x: x)
    torch.testing.assert_close(weight, rotated_weight, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(second, phase * first, rtol=1e-5, atol=1e-6)
