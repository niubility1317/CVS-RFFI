"""Cross-branch cues for refining the native waveform before its final stages."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


class CoarseCorrection(nn.Module):
    """Use the secondary envelope to refine amplitude, phase and local timing."""

    LIMIT = .12

    def __init__(self, width=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(8, width, 9, padding=4), nn.SiLU(),
            nn.Conv1d(width, width, 9, padding=16, dilation=4), nn.SiLU(),
            zero_output(nn.Conv1d(width, 4, 1)),
        )

    @staticmethod
    def block_power(magnitude):
        blocks = magnitude.unflatten(-1, (8, -1))
        return blocks.square().mean(-1, keepdim=True).expand_as(blocks).flatten(-2)

    def forward(self, raw, primary, secondary):
        scale = rms(primary)
        received, base = raw / scale, primary / scale
        rx, magnitude = received.abs(), base.abs()
        hint = secondary.abs() / rms(secondary)
        cross = received * base.conj()
        agreement = cross / (rx * magnitude).clamp_min(1.e-6)
        features = torch.stack((rx, magnitude, hint, (received - base).abs(), agreement.real,
                                agreement.imag, self.block_power(magnitude), self.block_power(hint)), dim=1)
        gain, phase, slope, quadrature = (.12 * self.net(features.clamp(-8, 8)).tanh()).unbind(1)
        ahead = torch.cat((primary[:, 1:], primary[:, -1:]), dim=1)
        behind = torch.cat((primary[:, :1], primary[:, :-1]), dim=1)
        derivative = .5 * (ahead - behind)
        adjustment = torch.complex(gain, phase) * primary + torch.complex(slope, quadrature) * derivative
        return adjustment * (self.LIMIT * scale / rms(adjustment)).clamp_max(1.)


def native_coarse_frames(model, raw):
    local = model.packet.prepare_coarse(raw, static_band=True)
    posterior = model.physical.prepare_coarse(raw)
    return local, posterior, local.waveform * local.packet_scale, complex_iq(posterior.coarse) * posterior.scale


class UnifiedCoarseFusion(nn.Module):
    """Combine both coarse paths and run the source-selected full restoration."""

    def __init__(self, model, anchor, correction=None):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected strong branch')
        self.model = model
        self.anchor = anchor
        self.correction = CoarseCorrection() if correction is None else correction

    def prepare(self, raw):
        return native_coarse_frames(self.model, raw)

    def restore_prepared(self, raw, frame, correction, *, include_reference=False):
        local, posterior, plain, unfolded = frame
        if self.anchor == 1:
            delta = correction(raw, plain, unfolded)
            output = self.model.packet.finish_coarse(local, static_band=True, adjustment=delta)
            valid = torch.isfinite(output).all()
            if include_reference:
                reference = self.model.packet.finish_coarse(local, static_band=True)
                valid = valid & torch.isfinite(reference).all()
        else:
            delta = correction(raw, unfolded, plain)
            output, _, valid = self.model.physical.solve_prepared(
                posterior, reuse_innovation=True, adjustment=delta)
            if include_reference:
                reference, _, reference_valid = self.model.physical.solve_prepared(posterior, reuse_innovation=True)
                valid = valid & reference_valid
        result = output, delta, valid & torch.isfinite(delta).all()
        return (*result, reference) if include_reference else result

    def restore(self, raw, *, include_reference=False):
        return self.restore_prepared(raw, self.prepare(raw), self.correction, include_reference=include_reference)

    def run_native(self, received):
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        output, _, valid = self.restore(raw)
        return (pair(output) if paired else output), valid

    def forward(self, received):
        validate_native_iq(received)
        output, valid = self.run_native(received)
        if not bool(valid):
            raise FloatingPointError('Invalid native coarse correction')
        return output
