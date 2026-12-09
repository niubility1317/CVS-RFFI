import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_delta_phase import (
    DeltaPhaseCalibrator, phase_basis, phase_coefficients, phase_probes, phase_teacher, phase_wave, rotate_on_cap,
)
from experiments.pamf_lora_main.w24_r31_delta_phase_fit import aperture_probes, endpoints, loss
from experiments.pamf_lora_main.w24_r31_direction_metric import Start


class IdentityMetric:
    def __call__(self, wave):
        return wave.unflatten(-1, (8, 1024))

    def adjoint(self, wave):
        return wave.flatten(-2)

    def objective(self, estimate, target):
        return (estimate - target).abs().square().sum(-1)


def fixture():
    generator = torch.Generator().manual_seed(204)
    base = torch.randn(2, 8192, dtype=torch.complex64, generator=generator)
    active = torch.tensor([True, False])
    legacy = chirp_shape(.01 * base.roll(37, -1), base) * active[:, None]
    origin = torch.zeros_like(base)
    return base, legacy, origin, active


def test_phase_tangent_removes_gain_and_radial_directions():
    base, legacy, origin, _ = fixture()
    basis = phase_basis(base, legacy - origin)
    assert basis[0].abs().any() and not basis[1].abs().any()
    torch.testing.assert_close(phase_coefficients(basis, base), torch.zeros_like(basis[..., 0].real), atol=3e-6, rtol=0.)
    torch.testing.assert_close(phase_coefficients(basis, 1j * base), torch.zeros_like(basis[..., 0].real), atol=3e-6, rtol=0.)
    torch.testing.assert_close(phase_coefficients(basis, legacy), torch.zeros_like(basis[..., 0].real), atol=3e-6, rtol=0.)


def test_same_dose_cap_and_teacher_improvement():
    base, legacy, origin, active = fixture()
    basis = phase_basis(base, legacy - origin)
    theta = torch.ones_like(basis[..., 0].real) * .05
    tangent = phase_wave(basis, theta)
    inputs = base, base, base, tangent * .5, (legacy + tangent * .5).norm(dim=-1), active
    result = rotate_on_cap(inputs, legacy, origin, tangent)
    torch.testing.assert_close(result.norm(dim=-1), legacy.norm(dim=-1), atol=3e-6, rtol=2e-5)
    assert ((inputs[3] + result).norm(dim=-1) <= inputs[4] + 3e-6).all()
    assert not result[1].abs().any()
    room = (*inputs[:3], torch.zeros_like(base), torch.tensor([4., 4.]), active)
    metric = IdentityMetric()
    coefficients, learned = phase_teacher(metric, room, legacy, origin, basis, legacy + tangent)
    assert coefficients[0].abs().any()
    assert (metric.objective(learned, legacy + tangent)[0] < metric.objective(legacy, legacy + tangent)[0])


def test_zero_phase_is_exact_and_differentiable():
    base, legacy, origin, active = fixture()
    basis = phase_basis(base, legacy)
    coefficients = torch.zeros_like(basis[..., 0].real, requires_grad=True)
    inputs = base, base, base, torch.zeros_like(base), torch.ones(2) * 4., active
    edit = rotate_on_cap(inputs, legacy, origin, phase_wave(basis, coefficients))
    assert torch.equal(edit, legacy)
    orientation = phase_wave(basis, torch.ones_like(coefficients))
    derivative, = torch.autograd.grad((edit * orientation.conj()).real.sum(), coefficients)
    assert derivative.isfinite().all() and derivative[0].abs().any() and not derivative[1].abs().any()


def test_phase_probes_stay_in_deployable_span_at_the_budget_boundary():
    base, legacy, origin, active = fixture()
    basis = phase_basis(base, legacy)
    tilt = basis[:, :, 0].flatten(-2)
    old = .5 * tilt
    radius = (old + legacy).norm(dim=-1)
    inputs = base, base, base, old, radius, active
    coefficients = torch.zeros_like(basis[..., 0].real)
    probes = phase_probes(inputs, legacy, origin, basis, coefficients)
    assert any((first - second)[0].abs().any() for first, second in probes)
    columns = torch.cat((basis[0].real, basis[0].imag), dim=-1).mT
    for pair in probes:
        for edit in pair:
            assert ((old + edit).norm(dim=-1) <= radius + 3e-6).all()
            torch.testing.assert_close(edit.norm(dim=-1), legacy.norm(dim=-1), atol=3e-6, rtol=0.)
            rotate = (edit - legacy * ((edit * legacy.conj()).real.sum(-1, keepdim=True) /
                                       legacy.abs().square().sum(-1, keepdim=True).clamp_min(1e-8)))[0]
            chunk = rotate.unflatten(-1, (8, 1024))
            reference = torch.cat((chunk.real, chunk.imag), dim=-1)[..., None]
            fit = columns @ (torch.linalg.pinv(columns, rtol=1e-5) @ reference)
            torch.testing.assert_close(reference, fit, atol=2e-6, rtol=0.)


def test_both_phase_training_objectives_update_the_specialized_head():
    base, legacy, origin, active = fixture()
    basis = phase_basis(base, legacy)
    teacher_signal = legacy + phase_wave(basis, torch.ones_like(basis[..., 0].real) * .03)
    inputs = base + .10 * base.roll(5, -1), base, base, torch.zeros_like(base), torch.full((2,), 4.), active
    metric = IdentityMetric()
    start = Start(legacy * .7, legacy, base.unflatten(-1, (8, 1024)), torch.full((2, 1, 1), .2))
    goal, teacher = phase_teacher(metric, inputs, legacy, origin, basis, teacher_signal)
    probes = aperture_probes(metric, inputs, legacy, origin, basis, goal)
    packed = inputs, legacy, origin, teacher_signal, torch.ones(2, 1), start, goal, teacher, *probes
    model = DeltaPhaseCalibrator()
    for preference in (False, True):
        estimate, coefficients = endpoints(model, metric, inputs, legacy, origin, start, all_outputs=False)
        torch.testing.assert_close(estimate, legacy, atol=0., rtol=0.)
        cost = loss(metric, packed, estimate, coefficients, preference=preference)
        derivative, = torch.autograd.grad(cost, model.output.weight)
        assert derivative.isfinite().all() and derivative.abs().any()
