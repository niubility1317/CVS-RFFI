"""Calibrate local real-gain and conjugate-gradient writeback with exact source pairs."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq, power
from .source_pair_consistency_model import soft_clip
from .trace_coupled_iq_model import ARMS as TRACE_ARMS, TraceRestorer, trace_loss


ARMS = ("joint_window_dose", "separate_window_dose")
WINDOW = 32
GAIN_LIMIT = .35


def window_mean(values):
    return values.unflatten(-1, (-1, WINDOW)).mean(-1)


def expand_window(values):
    return values.repeat_interleave(WINDOW, dim=-1)


def projection(direction, residual):
    energy = window_mean(direction.abs().square())
    alignment = window_mean((direction.conj() * residual).real)
    return alignment / energy.clamp_min(1e-8), energy


class Writeback(NamedTuple):
    center: torch.Tensor
    radial: torch.Tensor
    tangent: torch.Tensor
    gain: torch.Tensor
    doses: torch.Tensor

    def radial_only(self):
        return self.center + expand_window(self.doses[:, 0]) * self.radial


class DoseRestorer(TraceRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown local dose architecture")
        super().__init__(TRACE_ARMS[0])
        self.separate = arm == ARMS[1]
        self.write = ConvStack(8, 3 if self.separate else 2, (1, 4, 16, 48))

    def writeback(self, measurement, error, filled, inverse, delay, support, bound):
        center = (1 - delay) * measurement + delay * filled
        residual = inverse - center
        inputs = torch.cat((iq(center), iq(residual), iq(error), iq(measurement)), 1)
        controls = window_mean(self.write(inputs))
        gain = GAIN_LIMIT * controls[:, 0].tanh()
        radial_axis = center * support
        radial = expand_window(gain) * radial_axis
        # Remove the pointwise real-gain component of the CG direction before dosing it.
        local_radial = ((residual * center.conj()).real / center.abs().square().clamp_min(1e-8)) * center
        tangent = support * soft_clip(residual - local_radial, .15 + .75 * bound)
        doses = F.hardsigmoid(controls[:, 1:])
        if not self.separate:
            doses = doses.expand(-1, 2, -1)
        write = Writeback(center, radial, tangent, gain, doses)
        final = write.radial_only() + expand_window(doses[:, 1]) * tangent
        return final, center + radial + tangent, write


def dose_loss(model, state, observed, clean, reference, signal, active, probes, ends, *, delay_target, phase_rate):
    loss = trace_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                      delay_target=delay_target, phase_rate=phase_rate, canonical_output=True)
    write = state.raw.write
    with torch.no_grad():
        residual = reference / state.raw.scale - write.center
        gain_target, gain_energy = projection(write.center * state.mask, residual)
        gain_target = gain_target.clamp(-GAIN_LIMIT, GAIN_LIMIT)
        radial, tangent = write.radial, write.tangent
        directions = (radial, tangent) if model.separate else (radial + tangent,)
        oracle, energy = zip(*(projection(d, residual) for d in directions), strict=True)
        dose_target = torch.stack(oracle, 1).clamp(0, 1)
        dose_weight = torch.stack(energy, 1)
    gains = (gain_energy * (write.gain - gain_target).square()).mean()
    n = len(directions)
    doses = (dose_weight * (write.doses[:, :n] - dose_target).square()).sum(1).mean()
    roughness = (write.doses.diff(dim=-1).square() * .25 + write.gain.diff(dim=-1).square()[:, None]).mean()
    # Energy weighting penalizes the cost of a mistaken dose without emphasizing tiny directions.
    return loss + .50 * gains + .80 * doses + .015 * roughness


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return dose_loss(model, model(y, details=True), y, clean, reference, signal, active, (p, ap, ah), ends, **labels)
