import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_inherited import IdentityRealMix
from experiments.pamf_lora_main.dura_real_gain_inherited_source import PHASE_STEPS, STEPS, fit, phase_of


def test_real_mix_starts_as_exact_anchor_and_learns_from_packet():
    torch.manual_seed(1)
    mixer = IdentityRealMix()
    received = torch.randn(3, 256, dtype=torch.complex64)
    anchor = torch.randn(3, 256, dtype=torch.complex64)
    physical = torch.randn(3, 256, dtype=torch.complex64)
    actual = mixer(received, anchor, physical)
    torch.testing.assert_close(actual, anchor, rtol=0, atol=0)
    actual.real.square().mean().backward()
    assert torch.isfinite(mixer.net[-1].weight.grad).all()
    assert mixer.net[-1].weight.grad.norm() > 0


def test_mixing_is_independent_per_packet():
    torch.manual_seed(2)
    mixer = IdentityRealMix()
    torch.nn.init.normal_(mixer.net[-1].weight, std=.01)
    packets = [torch.randn(3, 256, dtype=torch.complex64) for _ in range(3)]
    whole = mixer(*packets)
    separate = torch.cat([mixer(*(x[i:i+1] for x in packets)) for i in range(3)])
    torch.testing.assert_close(whole, separate, rtol=1e-5, atol=1e-6)


def test_mixing_rejects_mismatched_packets():
    mixer = IdentityRealMix()
    packet = torch.randn(2, 256, dtype=torch.complex64)
    with pytest.raises(ValueError):
        mixer(packet, packet[:1], packet)
    with pytest.raises(ValueError):
        mixer(packet.real, packet.real, packet.real)


def test_fixed_schedule_and_run_boundary():
    assert phase_of(1) == phase_of(PHASE_STEPS) == 'physical'
    assert phase_of(PHASE_STEPS+1) == phase_of(STEPS) == 'joint'
    for step in (0, STEPS+1):
        with pytest.raises(ValueError): phase_of(step)
    with pytest.raises(ValueError): fit({'dataset':'lora', 'run_id':'other'}, smoke=True)
