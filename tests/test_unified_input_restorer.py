import pytest
import torch
from experiments.pamf_lora_main import unified_input_restorer as restorer

from experiments.pamf_lora_main.unified_input_restorer import (
    GAIN_BOUND, PHYSICAL_BOUND, UnifiedInputRestorer, bounded_physical_output,
)


@pytest.mark.parametrize('width', [256, 8192])
def test_input_restorer_is_identity_at_initialization_and_caps_the_edits(width):
    torch.manual_seed(44)
    model = UnifiedInputRestorer().eval()
    iq = 1.5 * torch.randn(2, width, dtype=torch.complex64)
    with torch.no_grad():
        fused, amplitude, _ = model(iq, return_branches=True)
        torch.testing.assert_close(fused, iq, rtol=0, atol=0)
        torch.testing.assert_close(amplitude, iq, rtol=0, atol=0)
        model.spectral_gain[-1].bias.fill_(3)
        model.physical_weight[-1].bias.fill_(4)
        model.prior.out.bias.fill_(3)
        fused, amplitude, _ = model(iq, return_branches=True)
        rms = lambda values: values.abs().square().mean(-1).sqrt()
        assert torch.all(rms(amplitude - iq) <= (GAIN_BOUND + 1.e-6) * rms(iq))
        assert torch.all(rms(fused - amplitude) <= (PHYSICAL_BOUND + 1.e-6) * rms(iq))
        original_fft = torch.fft.fft(iq, norm='ortho')
        usable = original_fft.abs() > .02
        relative = torch.fft.fft(amplitude, norm='ortho')[usable] / original_fft[usable]
        assert torch.all(relative.real <= 1 + GAIN_BOUND + 1.e-4)
        assert torch.all(relative.real >= 1 - GAIN_BOUND - 1.e-4)
        torch.testing.assert_close(relative.imag, torch.zeros_like(relative.imag), rtol=0, atol=1.e-4)


def test_physics_learns_at_initial_identity_via_the_auxiliary_loss():
    torch.manual_seed(3)
    model = UnifiedInputRestorer()
    signal = torch.randn(2, 256, dtype=torch.complex64)
    clean = .8 * signal + .05 * signal.roll(1, dims=-1)
    recovered, _, physical = model(signal, return_branches=True)
    loss = (recovered - clean).abs().square().mean() + .05 * (physical - clean).abs().square().mean()
    loss.backward()
    for grad in (model.spectral_gain[-1].weight.grad, model.prior.out.weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().amax() > 0


def test_physical_teacher_input_caps_the_edit_and_retains_its_direction():
    torch.manual_seed(32)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    physics = (raw + 4 * torch.randn_like(raw)).requires_grad_()
    reflected = bounded_physical_output(raw, physics)
    residual = reflected - raw
    cap = PHYSICAL_BOUND * raw.abs().square().mean(-1).sqrt()
    torch.testing.assert_close(residual.abs().square().mean(-1).sqrt(), cap)
    alignment = residual * (physics - raw).conj()
    assert torch.all(alignment.real >= 0)
    torch.testing.assert_close(alignment.imag, torch.zeros_like(alignment.imag), atol=2.e-6, rtol=0)
    reflected.real.mean().backward()
    assert torch.isfinite(physics.grad).all() and physics.grad.abs().amax() > 0


def test_map_projection_limits_the_state_before_the_next_stage(monkeypatch):
    observed_states = []

    def overshoot(action, observed, prior, variance, *, steps, initial):
        assert steps == 2
        observed_states.append((initial - observed).abs().square().mean(-1).sqrt())
        return observed + 4. * initial

    monkeypatch.setattr(restorer, 'weighted_map', overshoot)
    model = UnifiedInputRestorer(project_map_steps=True)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        _, _, physical = model(raw, return_branches=True)
    assert len(observed_states) == 2
    torch.testing.assert_close(observed_states[0], torch.zeros_like(observed_states[0]))
    torch.testing.assert_close(observed_states[1], torch.full_like(observed_states[1], PHYSICAL_BOUND))
    rms = (physical - raw).abs().square().mean(-1).sqrt()
    assert torch.all(rms <= (PHYSICAL_BOUND + 1.e-6) * raw.abs().square().mean(-1).sqrt())


def test_measurement_reference_does_not_change_the_iq_only_path():
    torch.manual_seed(61)
    model = UnifiedInputRestorer(project_map_steps=True)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    observed = 1.3 * clean.roll(1, dims=-1)
    output = model(observed, return_branches=True)
    fitted = model(observed, measurement_reference=clean)
    for plain, paired in zip(output, fitted[:3], strict=True):
        torch.testing.assert_close(plain, paired, atol=0, rtol=0)
    torch.testing.assert_close(fitted[3], model.predict_observation(observed, clean))
    (fitted[3] - observed).abs().square().mean().backward()
    gradient = model.estimator.global_head.weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().amax() > 0
