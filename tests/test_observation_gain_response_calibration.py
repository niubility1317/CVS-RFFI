import pytest
import torch

from experiments.pamf_lora_main import observation_gain_response_calibration as run


class IdentityAction:
    def apply(self, value):
        return value

    def adjoint(self, value):
        return value


def shift(value, offset):
    moved = torch.zeros_like(value)
    if offset > 0:
        moved[..., offset:] = value[..., :-offset]
    else:
        moved[..., :offset] = value[..., -offset:]
    return moved


@pytest.mark.parametrize("length", (256, 8192))
def test_calibration_recovers_signed_delay_and_gain_on_independent_probe(length):
    rng = torch.Generator().manual_seed(13)
    fit, held = (run.qpsk(2, length, "cpu", rng) for _ in range(2))
    offsets = (13, -17)
    gain = torch.tensor([[.7 + .5j], [1.1 - .4j]])
    target_fit = gain * torch.stack([shift(row, offset) for row, offset in zip(fit, offsets, strict=True)])
    target_held = gain * torch.stack([shift(row, offset) for row, offset in zip(held, offsets, strict=True)])
    actions, stats = run.calibrate(IdentityAction(), fit, target_fit)
    assert tuple(stats["delay_samples"]) == offsets
    torch.testing.assert_close(actions["gain_delay"].apply(held), target_held, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actions["fir"].apply(held), target_held, atol=2e-5, rtol=2e-5)


def test_filter_adds_shape_beyond_gain_and_delay_and_preserves_the_adjoint():
    rng = torch.Generator().manual_seed(133)
    fit, held = (run.qpsk(1, 256, "cpu", rng) for _ in range(2))
    gain = .81 + .42j

    def exact(p):
        delayed = shift(p, 22)
        return gain * delayed + .26j * shift(delayed, -2)

    actions, stats = run.calibrate(IdentityAction(), fit, exact(fit))
    shape = actions["fir"]
    assert stats["delay_samples"] == [22]
    assert (shape.apply(held) - exact(held)).abs().max().item() < .001
    assert (actions["gain_delay"].apply(held) - exact(held)).abs().mean().item() > .15
    lhs = (shape.apply(fit).conj() * held).sum().real
    rhs = (fit.conj() * shape.adjoint(held)).sum().real
    torch.testing.assert_close(lhs, rhs, atol=5e-5, rtol=1e-5)


@pytest.mark.parametrize("length", (256, 8192))
def test_windowed_ramp_keeps_delay_evidence_when_phase_rotates(length):
    rng = torch.Generator().manual_seed(13)
    fit, held = (run.qpsk(2, length, "cpu", rng) for _ in range(2))
    offsets = (17, -24)
    cycles = torch.tensor([5.5, -6.25])
    phase = 2 * torch.pi * cycles[:, None] * torch.arange(length) / length
    rotation = torch.polar(torch.ones_like(phase), phase)

    def exact(p):
        delayed = torch.stack([shift(row, offset) for row, offset in zip(p, offsets, strict=True)])
        return rotation * (.86 * delayed + .11j * shift(delayed, -2))

    corrected, delay, drift = run.drift_calibrate(IdentityAction(), fit, exact(fit), run.TIMING_WINDOWS)
    assert tuple(delay) == offsets and drift == cycles.tolist()
    torch.testing.assert_close(corrected.apply(held), exact(held), atol=.001, rtol=.001)
    lhs = (corrected.apply(fit).conj() * held).sum().real
    rhs = (fit.conj() * corrected.adjoint(held)).sum().real
    torch.testing.assert_close(lhs, rhs, atol=5e-4, rtol=1e-5)
