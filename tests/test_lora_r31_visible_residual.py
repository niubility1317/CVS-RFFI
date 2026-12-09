from types import SimpleNamespace

import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_aperture_writeback import ApertureMetric
from experiments.pamf_lora_main.w24_r31_direction_metric import Start
from experiments.pamf_lora_main.w24_r31_visible_residual import (
    VisibleResidual, tangent_projection, visible_lift, visible_readouts, visible_rotation, visible_teacher,
)
from experiments.pamf_lora_main.w24_r31_visible_residual_fit import train_loss


def make_case():
    rng = torch.Generator().manual_seed(207)
    starts = torch.arange(8)[:, None] * 1024
    center = starts[:, :, None] + torch.arange(169, 937, 2)[None, :, None] + torch.tensor([-1, 0, 1])
    edges = starts + torch.cat((torch.arange(24), torch.arange(1000, 1024)))
    metric = ApertureMetric(SimpleNamespace(indices=center, taps=torch.tensor([.25, .5, .25]), edges=edges))
    base = torch.randn(2, 8192, dtype=torch.complex64, generator=rng)
    active = torch.tensor([True, False])
    origin = chirp_shape(.003 * base.roll(11, -1), base) * active[:, None]
    legacy = origin + chirp_shape(.01 * base.roll(41, -1), base) * active[:, None]
    added = torch.randn(2, 8192, dtype=base.dtype, generator=rng) * .10
    start = Start(legacy, legacy, base.unflatten(-1, (8, 1024)), torch.full((2, 1, 1), .1))
    inputs = base + added, base, base, torch.zeros_like(base), torch.full((2,), 4.), active
    return metric, inputs, origin, start


def test_lift_uses_visible_tangents_and_preserves_budget():
    metric, inputs, origin, start = make_case()
    _, _, base, _, _, active = inputs
    ray = start.legacy - origin
    target = .01 * metric(base.roll(5, -1))
    direction = visible_lift(metric, target, base, ray)
    assert (metric(direction) - target).norm() < target.norm()
    torch.testing.assert_close(tangent_projection(direction, base, ray), direction, atol=2e-7, rtol=1e-5)
    # A native vector in null(A) and orthogonal to the gain and dose constraints
    # cannot be introduced by a solve using only the projected adjoint.
    invisible = torch.zeros_like(base)
    invisible[:, 30:150] = base[:, 31:151]
    shaped = chirp_shape(invisible[:, :1024], base[:, :1024] * (invisible[:, :1024] != 0))
    invisible[:, :1024] = shaped
    local_ray = ray[:, :1024] * (invisible[:, :1024] != 0)
    local_ray = chirp_shape(local_ray, base[:, :1024] * (invisible[:, :1024] != 0))
    invisible[:, :1024] -= local_ray * ((local_ray.conj() * shaped).sum(-1, keepdim=True).real /
                                          local_ray.abs().square().sum(-1, keepdim=True).clamp_min(1e-12))
    assert invisible.norm() > 0 and torch.count_nonzero(metric(invisible)) == 0
    overlap = (invisible.conj() * direction).sum(-1).real
    torch.testing.assert_close(overlap, torch.zeros_like(overlap), atol=3e-6, rtol=0.)
    old = direction * .12
    radius = (old + start.legacy).norm(dim=-1)
    boundary = *inputs[:3], old, radius, active
    result = visible_rotation(boundary, start.legacy, origin, direction)
    assert ((old + result).norm(dim=-1) <= radius + 2e-6).all()
    torch.testing.assert_close((result - origin).norm(dim=-1), ray.norm(dim=-1))
    assert torch.equal(result[~active], start.legacy[~active])


def test_exact_reference_teacher_improves_and_both_objectives_train_at_zero():
    metric, inputs, origin, start = make_case()
    reference = start.legacy + .02 * inputs[2].roll(5, -1)
    requested, teacher = visible_teacher(metric, inputs, start.legacy, origin, reference)
    assert metric.objective(teacher, reference)[0] < metric.objective(start.legacy, reference)[0]
    model = VisibleResidual()
    outputs, proposal = visible_readouts(model, metric, inputs, start.legacy, origin, start, all_outputs=True)
    assert all(torch.equal(output, start.legacy) for output in outputs)
    packed = inputs, start.legacy, origin, reference, torch.ones(2, 1), start, requested, teacher
    derivatives = []
    for exact_noise in (False, True):
        edit, proposal = visible_readouts(model, metric, inputs, start.legacy, origin, start, all_outputs=False)
        loss = train_loss(metric, packed, edit, proposal, exact_noise_proposal=exact_noise)
        grad, = torch.autograd.grad(loss, model.field.direct.weight)
        assert grad.isfinite().all() and grad.abs().any()
        derivatives.append(grad)
    assert not torch.equal(*derivatives)
