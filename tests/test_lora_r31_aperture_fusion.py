import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_aperture_fusion import ApertureFusion, balanced_edit, readouts, signature_error
from experiments.pamf_lora_main.w24_r31_aperture_fusion_fit import loss
from experiments.pamf_lora_main.w24_r31_direction_metric import Start


class SampleMetric:
    center_size = 384
    step = torch.tensor(1.)

    def __call__(self, wave):
        return wave.unflatten(-1, (8, 1024))[..., :432]

    def adjoint(self, wave):
        return torch.nn.functional.pad(wave, (0, 592)).flatten(1)


def test_joint_writeback_preserves_bypass_and_updates_both_proposals():
    metric = SampleMetric()
    base = torch.ones(2, 8192, dtype=torch.complex64)
    active = torch.tensor([True, False])
    old = base * 0
    radius = torch.ones(2)
    legacy = chirp_shape(base * torch.linspace(0, .01, 8192), base) * active[:, None]
    inputs = base, base, base, old, radius, active
    native = torch.zeros_like(base, requires_grad=True)
    aperture = torch.zeros_like(metric(base), requires_grad=True)
    estimate = balanced_edit(metric, inputs, legacy, native, aperture)
    assert torch.equal(estimate, legacy)
    target = torch.complex(torch.zeros_like(base.real), torch.sin(torch.arange(8192).float().expand_as(base.real)))
    score = (estimate * target.conj()).real.sum()
    gradients = torch.autograd.grad(score, (native, aperture))
    assert all(gradient.isfinite().all() and gradient[0].abs().any() and not gradient[1].abs().any()
               for gradient in gradients)

    estimate = balanced_edit(metric, inputs, legacy, 4 * target, 6 * metric(target))
    torch.testing.assert_close(chirp_shape(estimate, base), estimate, atol=2e-6, rtol=0.)
    assert (estimate.norm(dim=-1) <= radius + 2e-6).all()
    assert not estimate[1].abs().any()


def test_rf_signature_detects_signed_phase_changes_with_identical_power():
    phase = torch.arange(432).float().view(1, 1, -1).expand(1, 8, -1) * .15
    reference = torch.polar(torch.ones_like(phase), phase)
    torch.testing.assert_close(signature_error(reference, reference), torch.zeros(1))
    torch.testing.assert_close(reference.conj().abs(), reference.abs())
    assert signature_error(reference.conj(), reference).item() > .1


def test_native_and_aperture_heads_train_through_both_objectives():
    metric = SampleMetric()
    frame = torch.ones(2, 8, 1024, dtype=torch.complex64)
    base = frame.flatten(1)
    position = torch.linspace(0., 12., 8192).expand_as(base.real)
    legacy = chirp_shape(.01j * position.sin(), base)
    target = chirp_shape(.004 * position.cos() + .025j * position.sin(), base)
    observed = base + .02 * (position * 4.).cos() + .015j * (position * 6.).sin()
    start = Start(legacy / 2, legacy, frame, torch.full((2, 1, 1), .2))
    inputs = observed, base, base, torch.zeros_like(base), torch.ones(2) * 10., torch.ones(2, dtype=torch.bool)
    origin = torch.zeros_like(base)
    packed = inputs, legacy, origin, target, torch.ones(2, 1), start, target
    network = ApertureFusion()
    parameters = network.native.field.direct.weight, network.aperture.direct.weight
    for signature in (False, True):
        proposals = network.proposals(metric, inputs, legacy, origin, start)
        joint = readouts(metric, inputs, legacy, start, *proposals)[3]
        value = loss(metric, packed, proposals, joint, signature=signature)
        gradients = torch.autograd.grad(value, parameters)
        assert all(gradient.isfinite().all() and gradient.abs().any() for gradient in gradients)
