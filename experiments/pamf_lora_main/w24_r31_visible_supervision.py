"""Build signed visible-coordinate teachers from labeled generic source pairs."""

import torch
from torch.nn import functional as F

from .w24_r31_consensus import packet_mse
from .w24_r31_direction_metric_fit import active_mean
from .w24_r31_sensitive_oracle import margin_rows, orthonormal_rows, reader_input
from .w24_r31_visible_residual import visible_lift, visible_rotation


def request_rows(metric, layout, base, ray, native_rows):
    """Pull native classifier derivatives back through the deployed linear inverse."""
    with torch.enable_grad():
        request = torch.zeros_like(layout).requires_grad_(True)
        native = visible_lift(metric, request, base, ray)
        rows = []
        for index, covector in enumerate(native_rows.unbind(dim=1)):
            dot = (covector.conj() * native).real.sum()
            derivative, = torch.autograd.grad(dot, request, retain_graph=index + 1 < native_rows.shape[1])
            rows.append(derivative.flatten(1))
    return orthonormal_rows(torch.stack(rows, dim=1))


def coordinates(rows, request):
    return (rows.conj() * request.flatten(1)[:, None]).real.sum(-1)


def select_fraction(ce, error, active):
    """Allow only true-label improvements with near-neutral waveform error."""
    baseline = ce[:, :1]
    feasible = (ce < baseline - 1e-4) & (error <= 1.005 * error[:, :1] + 1e-7) & active[:, None]
    eligible = torch.where(feasible, ce, torch.inf)
    eligible[:, 0] = baseline[:, 0]
    return ce.new_tensor((0., .5, 1.))[eligible.argmin(dim=1)]


@torch.no_grad()
def feasible_coordinates(metric, aperture, reader, teacher_net, packed, labels):
    """Restrict the generic clean teacher to directions that help within the real budget."""
    inputs, _, origin, clean_edit, _, start, requested, clean_endpoint = packed
    base, active = inputs[2], inputs[-1]
    anchor_request = teacher_net(metric, inputs, origin, start)
    ray = start.legacy - origin

    def render(request):
        tangent = visible_lift(metric, request, base, ray)
        return visible_rotation(inputs, start.legacy, origin, tangent)

    anchor = render(anchor_request)
    native = margin_rows(reader, aperture, base + anchor, base + clean_endpoint, base + clean_edit, labels=labels)
    rows = request_rows(metric, anchor_request, base, ray, native) * active[:, None, None]
    direction = coordinates(rows, requested - anchor_request)
    change = (rows * direction[..., None]).sum(1).reshape_as(anchor_request)
    endpoints = (anchor, render(anchor_request + .5 * change), render(anchor_request + change))
    logits = reader(reader_input(aperture, torch.cat(tuple(base + point for point in endpoints))))[0]
    ce = F.cross_entropy(logits, labels.repeat(len(endpoints)), reduction='none').reshape(len(endpoints), -1).mT
    error = torch.stack(tuple(packet_mse(metric(point - clean_edit)) for point in endpoints), dim=-1)
    fraction = select_fraction(ce, error, active)
    anchor_coeff = coordinates(rows, anchor_request)
    power = direction.square().mean(-1).clamp_min(3e-5)
    return rows, anchor_coeff + fraction[:, None] * direction, power, fraction


def coordinate_loss(rows, target, power, proposal, active):
    residual = coordinates(rows, proposal) - target
    return active_mean(residual.square().mean(-1) / power, active)
