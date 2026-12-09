"""Learn native and W24 corrections and reconcile them under the original budget."""

import torch
from torch import nn

from .w24_r31_aperture_complement import CENTER, EDGE
from .w24_r31_consensus import iq_fields
from .w24_r31_direction_metric import DirectionRefinement
from .w24_r31_native_transfer import realize_edit
from .w24_r31_native_unroll import JointTemporalPrior


WAVE_ARM = 'native_aperture_fusion'
SIGNATURE_ARM = 'native_aperture_fusion_signature'
FUSION_RUNS = {
    WAVE_ARM: '20261209-phase1-lora-dura-r31-aperture-fusion-s2026120773-r01',
    SIGNATURE_ARM: '20261209-phase1-lora-dura-r31-aperture-fusion-signature-s2026120773-r01',
}
FUSION_GPUS = {WAVE_ARM: [3], SIGNATURE_ARM: [4]}
FUSION_MODES = ('nominal', 'r188_first_matched', 'native_only', 'joint_full', 'joint_half')
REGIONS = (CENTER, EDGE, EDGE)
WRITEBACK_STEPS = 3


def balanced_edit(metric, inputs, legacy, native_delta, aperture_delta):
    """Reconcile two independently estimated fields by constrained gradient steps."""
    _, _, base, old, radius, active = inputs
    native_proposal = legacy + native_delta
    aperture_proposal = metric(legacy) + aperture_delta
    current = realize_edit(native_proposal, base, old, radius, active)
    step = metric.step / (1. + metric.step)
    for _ in range(WRITEBACK_STEPS):
        mismatch = aperture_proposal - metric(current)
        direction = native_proposal - current + metric.adjoint(mismatch)
        current = realize_edit(current + step * direction, base, old, radius, active)
    # Avoid a numerical re-projection of the existing endpoint at initialization.
    unchanged = (native_delta.abs().amax(-1) == 0.) & (aperture_delta.abs().amax(dim=(-2, -1)) == 0.)
    return torch.where(unchanged[:, None], legacy + (current - current.detach()), current)


def aperture_axis(metric, carrier):
    frame = metric(carrier.flatten(-2))
    amplitude = frame.abs()
    return torch.where(amplitude > 1e-5, frame / amplitude.clamp_min(1e-5), 1.)


def signature_error(estimate, exact):
    """Match centered lag and image moments separately in each W24 region."""
    errors = []
    for predicted, target, width in zip(estimate.split(REGIONS, -1), exact.split(REGIONS, -1),
                                        (32, EDGE, EDGE), strict=True):
        normalizer = target.abs().square().mean(-1, keepdim=True).clamp_min(1e-5).sqrt()
        predicted, target = ((wave / normalizer).unflatten(-1, (-1, width)) for wave in (predicted, target))
        power_error = predicted.abs().square().mean(-1) - target.abs().square().mean(-1)
        predicted = predicted - predicted.mean(-1, keepdim=True)
        target = target - target.mean(-1, keepdim=True)
        terms = [power_error.square()]
        for lag in (1, 4, 12):
            p = (predicted[..., lag:] * predicted[..., :-lag].conj()).mean(-1)
            t = (target[..., lag:] * target[..., :-lag].conj()).mean(-1)
            terms.append((p - t).abs().square())
        p = (predicted[..., 4:] * predicted[..., :-4]).mean(-1)
        t = (target[..., 4:] * target[..., :-4]).mean(-1)
        terms.append((p - t).abs().square())
        errors.append(torch.stack(terms).mean(dim=(0, 2, 3)))
    return .5 * errors[0] + .25 * (errors[1] + errors[2])


class ApertureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.native = DirectionRefinement()
        self.aperture = JointTemporalPrior(channels=15)
        nn.init.zeros_(self.aperture.direct.weight)
        nn.init.zeros_(self.aperture.direct.bias)

    def proposals(self, metric, inputs, nominal, origin, start):
        observed, anchor, base, _, _, _ = inputs
        native_delta = self.native.native_delta(inputs, nominal, origin, start)
        reference = base + start.legacy
        phase = aperture_axis(metric, start.carrier)

        def align(value):
            return metric(value) * phase.conj() / start.sigma

        innovation = align(observed - reference)
        native = align(native_delta)
        peer = (innovation.sum(dim=1, keepdim=True) - innovation) / (innovation.shape[1] - 1)
        fields = iq_fields(innovation, align(anchor - reference), align(reference), align(start.legacy), native, peer)
        level = start.sigma.log().expand_as(innovation.real)
        local_fields = []
        for index, (field, level_part, innov_part) in enumerate(zip(fields.split(REGIONS, -1), level.split(REGIONS, -1),
                                                                  innovation.split(REGIONS, -1), strict=True)):
            position = torch.linspace(-1., 1., field.shape[-1], device=field.device).expand_as(level_part)
            region = torch.full_like(level_part, float(index - 1))
            features = torch.cat((field, torch.stack((level_part, position, region), dim=2)), dim=2)
            i, q, a, b = self.aperture(features).tanh().unbind(2)
            local_fields.append(.5 * torch.complex(i, q) + .35 * torch.complex(a, b) * innov_part)
        return native_delta, torch.cat(local_fields, dim=-1) * phase * start.sigma


def readouts(metric, inputs, nominal, start, native_delta, aperture_delta):
    _, _, base, old, radius, active = inputs
    native = realize_edit(start.legacy + native_delta, base, old, radius, active)
    joint = balanced_edit(metric, inputs, start.legacy, native_delta, aperture_delta)
    half = .5 * (start.legacy + joint)
    return nominal, start.legacy, native, joint, half
