"""Learn the sign of source-only, fixed-dose directional comparisons."""

import torch
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_r31_aperture_complement import CENTER, EDGE
from .w24_r31_fixed_dose import inner_real, redirect_edit


PACKET_ARM = 'native_direction_ranking_packet'
TILE_ARM = 'native_direction_ranking_tile'
RANKING_RUNS = {
    PACKET_ARM: '20261209-phase1-lora-dura-r31-direction-ranking-packet-s2026120773-r01',
    TILE_ARM: '20261209-phase1-lora-dura-r31-direction-ranking-tile-s2026120773-r01',
}
RANKING_GPUS = {PACKET_ARM: [3], TILE_ARM: [4]}
RANKING_WEIGHT = .35


def match(edit, origin, legacy, inputs):
    matched = redirect_edit(edit - origin, origin, legacy, *inputs[2:])
    unchanged = (edit == legacy).all(dim=-1, keepdim=True)
    return torch.where(unchanged, legacy + (matched - matched.detach()), matched)


def ranked_outputs(inputs, origin, outputs):
    nominal, legacy, native, joint, half = outputs
    return nominal, legacy, *(match(edit, origin, legacy, inputs) for edit in (native, joint, half))


def make_probes(inputs, origin, legacy, teacher):
    """Use signed, physically realizable perturbations at the previous dose."""
    observed, _, base, _, _, _ = inputs
    ray = legacy - origin
    norm = ray.norm(dim=-1, keepdim=True)
    unit = ray / norm.clamp_min(1e-8)
    residual = observed - base - legacy
    time = torch.linspace(-1., 1., CHIRP_POINTS, dtype=base.real.dtype, device=base.device)
    index = torch.arange(ray.shape[-1] // CHIRP_POINTS, device=base.device)
    alternating = (1 - 2 * (index % 2))[:, None]
    framed_ray = ray.unflatten(-1, (-1, CHIRP_POINTS))
    framed_residual = residual.reshape_as(framed_ray)
    guides = (residual, (1j * alternating * framed_residual).flatten(1),
              (1j * framed_ray * time).flatten(1), (1j * framed_ray * time.abs()).flatten(1))
    near = match(.60 * legacy + .40 * teacher, origin, legacy, inputs)
    comparisons = []
    for guide, center in zip(guides, (legacy, legacy, near, near), strict=True):
        feasible = chirp_shape(guide, base)
        tangent = feasible - inner_real(unit, feasible) * unit
        step = .35 * norm * tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        comparisons.append((match(center + step, origin, legacy, inputs), match(center - step, origin, legacy, inputs)))
    return tuple(comparisons)


def aperture_probes(metric, inputs, origin, legacy, teacher):
    positive, negative = zip(*make_probes(inputs, origin, legacy, teacher), strict=True)
    first, second = (metric(torch.stack(points, dim=1)) for points in (positive, negative))
    return first - second, .5 * (first + second)


def comparison(predicted, true, contrast):
    # At a common native dose, a positive gap favors the positive signed endpoint.
    energy = contrast.abs().square().sum(-1)
    scale = (energy * true.abs().square().sum(-1)).sqrt().clamp_min(1e-6)
    true_logit = 4. * (contrast.conj() * true).real.sum(-1) / scale
    predicted_logit = 4. * (contrast.conj() * predicted).real.sum(-1) / scale
    labels = true_logit.sigmoid()
    objective = F.binary_cross_entropy_with_logits(predicted_logit, labels, reduction='none')
    optimum = F.binary_cross_entropy_with_logits(true_logit, labels, reduction='none')
    weight = (energy / (energy + 1e-5)) * true_logit.tanh().abs()
    dims = tuple(range(1, weight.ndim))
    denominator = weight.sum(dim=dims).clamp_min(1e-6)
    agreement = (predicted_logit * true_logit > 0.).to(weight.dtype)
    return ((objective - optimum) * weight).sum(dim=dims) / denominator, (agreement * weight).sum(dim=dims) / denominator


def preference_loss(estimated, exact, difference, midpoint, *, local):
    prediction = estimated[:, None] - midpoint
    reference = exact[:, None] - midpoint
    if not local:
        return comparison(*(wave.flatten(2) for wave in (prediction, reference, difference)))
    regions = (CENTER, EDGE, EDGE)
    summaries = []
    for region, width in zip(zip(*(wave.split(regions, dim=-1) for wave in (prediction, reference, difference)),
                                   strict=True), (32, EDGE, EDGE), strict=True):
        summaries.append(comparison(*(wave.unflatten(-1, (-1, width)) for wave in region)))
    return tuple(.50 * values[0] + .25 * (values[1] + values[2]) for values in zip(*summaries, strict=True))
