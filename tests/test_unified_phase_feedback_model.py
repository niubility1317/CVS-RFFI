import pytest
import torch

from experiments.pamf_lora_main.unified_phase_feedback_model import UnifiedPhaseFeedback
from experiments.pamf_lora_main.unified_phase_feedback_train import set_stage


@pytest.mark.parametrize("length", [256, 8192])
def test_both_packet_lengths_share_one_model_and_preserve_anchor_phase(length):
    torch.manual_seed(12)
    model = UnifiedPhaseFeedback(feedback=True)
    received = 1.7 * torch.randn(1, length, dtype=torch.complex64)
    with torch.no_grad():
        restored, anchor, physical = model(received, return_branches=True)
        assert restored.shape == anchor.shape == physical.shape == received.shape
        assert restored.dtype == anchor.dtype == physical.dtype == received.dtype
        torch.testing.assert_close(model.anchor_only(received), anchor)
        torch.testing.assert_close(restored, anchor, atol=2e-6, rtol=2e-6)

        model.gain[-1].weight.normal_(std=0.1)
        model.gain[-1].bias.fill_(0.2)
        changed, anchor, _ = model(received, return_branches=True)
        anchor_fft = torch.fft.fft(anchor, norm="ortho")
        changed_fft = torch.fft.fft(changed, norm="ortho")
        valid = anchor_fft.abs() > 0.02
        ratio = changed_fft[valid] / anchor_fft[valid]
        assert (ratio.real.min() >= 0.75 - 1e-5).item()
        assert (ratio.real.max() <= 1.25 + 1e-5).item()
        torch.testing.assert_close(ratio.imag, torch.zeros_like(ratio.imag), atol=5e-5, rtol=0)
        assert not torch.allclose(changed, anchor)


def test_feedback_changes_second_solve_at_identical_weights_and_learns():
    torch.manual_seed(25)
    model = UnifiedPhaseFeedback(feedback=True)
    control = UnifiedPhaseFeedback(feedback=False)
    with torch.no_grad():
        model.gain[-1].weight.normal_(std=0.2)
        model.gain[-1].bias.fill_(0.5)
    control.load_state_dict(model.state_dict(), strict=True)
    received = torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        output0, anchor0, physics0 = control(received, return_branches=True)
    output1, anchor1, physics1 = model(received, return_branches=True)
    torch.testing.assert_close(anchor0, anchor1)
    assert (physics1 - physics0).abs().max().item() > 1e-4
    assert (output1 - output0).abs().max().item() > 1e-6

    clean = 0.7 * received + 0.1 * received.roll(1, dims=-1)
    loss = sum((value - clean).abs().square().mean() for value in (output1, anchor1, physics1))
    loss.backward()
    for branch in (model.coarse, model.estimator, *model.priors, model.gain):
        gradients = [p.grad for p in branch.parameters() if p.grad is not None]
        assert gradients and all(gradient.isfinite().all() for gradient in gradients)
        assert any(gradient.abs().max().item() > 0 for gradient in gradients)


@pytest.mark.parametrize('length,feedback', [(256, False), (8192, True)])
def test_physical_warmup_preserves_unroll_output_and_gradients(length, feedback):
    torch.manual_seed(31)
    model = UnifiedPhaseFeedback(feedback=feedback)
    set_stage(model, 'physical')
    received = torch.randn(1, length, dtype=torch.complex64)
    clean = received.roll(1, dims=-1)
    params = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)

    reference = model(received, return_branches=True)[2]
    reference_grads = torch.autograd.grad((reference - clean).abs().square().mean(), params)
    accelerated = model(received, physical_warmup=True)
    accelerated_grads = torch.autograd.grad((accelerated - clean).abs().square().mean(), params)

    torch.testing.assert_close(accelerated, reference, atol=0, rtol=0)
    for before, after in zip(reference_grads, accelerated_grads, strict=True):
        torch.testing.assert_close(after, before, atol=0, rtol=0)


def test_incompatible_packets_are_rejected():
    model = UnifiedPhaseFeedback(feedback=True)
    for packet in (torch.zeros(1, 256), torch.zeros(1, 128, dtype=torch.complex64),
                   torch.zeros(256, dtype=torch.complex64), torch.zeros(0, 256, dtype=torch.complex64)):
        with pytest.raises(ValueError, match="complex"):
            model(packet)
        with pytest.raises(ValueError, match="complex"):
            model.anchor_only(packet)
