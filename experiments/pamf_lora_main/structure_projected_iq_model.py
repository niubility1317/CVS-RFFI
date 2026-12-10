"""Write local real-gain or coherent phase directions at measured IQ energy."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq, power
from .overlap_innovation_iq_model import Frames, detail_cost
from .source_pair_consistency_model import no_wrap_advance
from .trace_coupled_iq_model import ARMS as TRACE_ARMS, TraceRestorer, trace_loss
from .trace_dose_iq_model import expand_window, projection, window_mean
from .supported_iq_model import TAIL, frame_masks


ARMS = ("spectral_real_writeback", "coherent_phase_writeback")
FRAME_LENGTHS = (32, 128)
BANDS = 8


def components(center, candidate, width):
    frames = Frames(center, width)
    z, d = frames.analysis(center), frames.analysis(candidate)
    energy = z.abs().square()
    dot = z.conj() * d
    numerator = dot.real.unflatten(-1, (BANDS, -1)).sum(-1)
    denominator = energy.unflatten(-1, (BANDS, -1)).sum(-1)
    real_gain = (numerator / denominator.clamp_min(1e-7)).clamp(-1., 1.)
    phase_gain = (dot.imag.sum(-1, keepdim=True) / energy.sum(-1, keepdim=True).clamp_min(1e-7)).clamp(-1., 1.)
    in_phase = z * real_gain.repeat_interleave(width // BANDS, dim=-1)
    quadrature = (1j * z) * phase_gain
    return frames.adjoint(in_phase), frames.adjoint(quadrature)


class Writeback(NamedTuple):
    advanced: torch.Tensor
    filled: torch.Tensor
    center: torch.Tensor
    tail_dose: torch.Tensor
    long_window: torch.Tensor
    radial: torch.Tensor
    proposal: torch.Tensor
    dose: torch.Tensor

    def matched_outputs(self):
        edit = self.proposal * expand_window(self.dose)
        radial_rms = window_mean(self.radial.abs().square()).clamp_min(1e-16).sqrt()
        edit_rms = window_mean(edit.abs().square()).clamp_min(1e-16).sqrt()
        comparable = (radial_rms > 1e-6) & (edit_rms > 1e-6)
        matched = self.radial * expand_window(comparable * edit_rms / radial_rms)
        projected = edit * expand_window(comparable)
        return self.center + matched, self.center + projected


class StructureRestorer(TraceRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown structure-preserving writeback")
        super().__init__(TRACE_ARMS[0])
        self.coherent_phase = arm == ARMS[1]
        self.write = ConvStack(8, 4 if self.coherent_phase else 3, (1, 4, 16, 48))

    def writeback(self, measurement, error, filled, inverse, delay, support, bound):
        advanced = (1 - delay) * measurement + delay * no_wrap_advance(measurement, TAIL)
        candidate = support * (inverse - advanced)
        features = torch.cat((iq(advanced), iq(candidate), iq(error), iq(measurement)), 1)
        controls = window_mean(self.write(features))
        tail_dose = controls[:, 0, -1:].sigmoid()
        center = advanced + tail_dose * (filled - advanced)
        long_window = controls[:, 1].sigmoid()

        (radial_short, phase_short), (radial_long, phase_long) = (
            components(advanced, candidate, width) for width in FRAME_LENGTHS
        )
        gate = expand_window(long_window)
        radial = support * (radial_short + gate * (radial_long - radial_short))
        direction = radial
        if self.coherent_phase:
            coherence = expand_window(controls[:, 3].sigmoid())
            phase = phase_short + gate * (phase_long - phase_short)
            direction = direction + coherence * support * phase

        # Bound the increment relative to the local IQ. The floor is 0.3% in near-clean observations.
        rms = window_mean(advanced.abs().square()).clamp_min(1e-8).sqrt()
        estimated_noise = ((bound - .015) / .65).clamp_min(0.)
        cap = (.003 + .15 * estimated_noise).clamp_max(.12) * rms
        edit_rms = window_mean(direction.abs().square()).clamp_min(1e-10).sqrt()
        proposal = direction * expand_window(cap / torch.maximum(edit_rms, cap))
        dose = controls[:, 2].sigmoid()
        write = Writeback(advanced, filled, center, tail_dose, long_window, radial, proposal, dose)
        return center + proposal * expand_window(dose), center + proposal, write


def structure_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
                   delay_target, phase_rate, output_target=None):
    loss = trace_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                      delay_target=delay_target, phase_rate=phase_rate, output_target=output_target)
    write = state.raw.write
    ref = reference / state.raw.scale
    disturbed = signal / state.raw.scale
    delayed = delay_target[:, None].to(ref.real.dtype)
    _, support = frame_masks(ref, delayed)
    target = disturbed + delayed * (ref - disturbed) if output_target is None else output_target
    missing = 1 - support
    with torch.no_grad():
        dose, energy = projection(write.proposal, target - write.center)
        tail = missing * (write.filled - write.advanced)
        tail_energy = power(tail)
        tail_dot = (tail.conj() * (ref - write.advanced)).real.mean(-1, keepdim=True)
        tail_target = (tail_dot / tail_energy.clamp_min(1e-8)).clamp(0, 1)
    dose_cost = (energy * (write.dose - dose.clamp(0, 1)).square()).mean()
    tail_cost = (tail_energy * (write.tail_dose - tail_target).square()).mean()
    local_shape = detail_cost(support * state.final, support * target).mean()
    return loss + .75 * dose_cost + .45 * tail_cost + .22 * local_shape


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return structure_loss(model, model(y, details=True), y, clean, reference, signal, active, (p, ap, ah),
                          ends, **labels)
