import pytest
import torch

from experiments.pamf_lora_main.star_sg_diversity import SourceChannel, MODES


@pytest.mark.parametrize("mode", MODES)
def test_refresh_is_repeatable_and_leaves_input_and_global_rng_intact(mode):
    channel = SourceChannel(mode, "cpu", 2026092702)
    x = torch.ones(48, 2, 8192) / 2**.5
    cached = -x
    original = x.clone()
    state = torch.random.get_rng_state()
    z, count = channel.mix(x, cached)
    changed = (z != cached).any(2).any(1)
    assert 0 < count == changed.sum() < len(x)
    torch.testing.assert_close(x, original)
    torch.testing.assert_close(cached, -original)
    torch.testing.assert_close(z.square().sum(1).mean(1), torch.ones(len(x)))
    torch.testing.assert_close(SourceChannel(mode, "cpu", 2026092702).mix(x, cached)[0], z)
    assert not torch.equal(z, channel.mix(x, cached)[0])
    assert torch.equal(state, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        channel.mix(x, cached[..., :128])


def test_echo_and_no_echo_share_selection_and_never_mix_examples():
    x = torch.randn(32, 2, 8192)
    cached = torch.zeros_like(x)
    def apply(mode, values):
        return SourceChannel(mode, "cpu", 11).mix(values, cached)[0]
    a, b = apply("fresh85", x), apply("echo85", x)
    assert torch.equal((a == 0).all(2), (b == 0).all(2))
    assert not torch.equal(a, b)
    x[1:] *= 100.
    torch.testing.assert_close(b[0], apply("echo85", x)[0])


def test_phase_process_stationary_variance_and_correlation():
    u = SourceChannel("fresh50", "cpu", 22).phase_process(256)
    assert abs(u.square().mean().item() - 1) < .13
    assert abs((u[:, :-1000] * u[:, 1000:]).mean().item() - .367879) < .1
