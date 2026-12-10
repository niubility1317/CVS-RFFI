"""Write physical innovations through the estimated receive operator."""

import torch
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq
from .replay_guided_solver import ARMS as REPLAY_ARMS, ReplayRestorer, replay_loss
from .trace_dose_iq_model import WINDOW, expand_window, window_mean


ARMS = ("receiver_transport_gain", "receiver_transport_phase")
COHERENT_WINDOW = 128


def smooth_gain(axis, proposed, width):
    """Estimate a real step along the phase-bearing IQ vector in each window."""
    inner = (axis.conj() * proposed).real.unflatten(-1, (-1, width)).mean(-1)
    norm = axis.abs().square().unflatten(-1, (-1, width)).mean(-1)
    ratio = inner / (.02 + norm)
    return F.interpolate(ratio[:, None], size=axis.shape[-1], mode="linear", align_corners=False)[:, 0]


def limited(proposed, cap):
    rms = window_mean(proposed.abs().square()).clamp_min(1e-10).sqrt()
    return proposed * expand_window(cap / torch.maximum(cap, rms))


class ReceiverTransportRestorer(ReplayRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown receiver-coordinate writeback")
        super().__init__(REPLAY_ARMS[0])
        self.phase = arm == ARMS[1]
        self.coherent_phase = False
        self.write = ConvStack(8, 3, (1, 4, 16, 48))
        self.transport = ConvStack(8, 3 if self.phase else 2, (1, 4, 16, 48))

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        predicted = action.apply(inverse)
        closure = predicted - measurement
        _, _, base = self.writeback(measurement, -closure, filled, inverse, delay, support, bound)
        # Both directions below live in the same receive coordinates as the packet.
        delivered = predicted - action.apply(anchor)
        inputs = torch.cat((iq(measurement), iq(predicted), iq(closure), iq(delivered)), 1)
        ctrl = window_mean(self.transport(inputs))
        blend = expand_window(ctrl[:, 0].sigmoid())
        sign = expand_window(ctrl[:, 1].tanh())
        direction = sign * (closure + blend * (delivered - closure))
        scales = expand_window(base.long_window)
        short = smooth_gain(measurement, direction, WINDOW)
        long = smooth_gain(measurement, direction, COHERENT_WINDOW)
        gain = short + scales * (long - short)
        radial = measurement * gain
        native = radial
        if self.phase:
            # This is a first-order phase adjustment along i*m. Its angle varies
            # smoothly over a wider window and is orthogonal to the radial term.
            axis = 1j * measurement
            angle = smooth_gain(axis, direction, COHERENT_WINDOW)
            phase_trust = expand_window(ctrl[:, 2].sigmoid())
            native = native + phase_trust * axis * angle
        rms = window_mean(measurement.abs().square()).clamp_min(1e-8).sqrt()
        noise = ((bound - .015) / .65).clamp_min(0.)
        cap = (.003 + .15 * noise).clamp_max(.12) * rms
        native = limited(native, cap)
        native_radial = limited(radial, cap)
        proposal = native + delay * (base.proposal - native)
        radial_only = native_radial + delay * (base.proposal - native_radial)
        write = base._replace(proposal=proposal, radial=radial_only)
        final = write.center + proposal * expand_window(write.dose)
        return final, write.center + proposal, write


def training_loss(model, y, _other, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return replay_loss(model, model(y, details=True), y, clean, reference, signal, active,
                       (p, ap, ah), ends, **labels)
