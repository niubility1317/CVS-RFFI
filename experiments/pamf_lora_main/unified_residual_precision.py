"""Both native paths use the same learned weighting of their final measurement residual."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_coarse_fusion import native_coarse_frames
from experiments.pamf_lora_main.unified_inherited_fusion import PacketCoarse, PosteriorLastStep, rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


class ResidualPrecision(nn.Module):
    """Represent one bounded signed change of observation odds in either coordinate system."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(10, 24, 7, padding=3), nn.SiLU(),
            nn.Conv1d(24, 24, 7, padding=9, dilation=3), nn.SiLU(),
            nn.Conv1d(24, 24, 7, padding=27, dilation=9), nn.SiLU(),
        )
        self.weight = zero_output(nn.Conv1d(48, 1, 1))

    def forward(self, measured, predicted, alternative):
        scale = rms(measured)
        y, x, a = measured / scale, predicted / scale, alternative / scale
        bounds = [(1. + z.abs().square()).sqrt() for z in (y, x, a)]
        corr_x, corr_a = (y * z.conj() / (bounds[0] * support) for z, support in zip((x, a), bounds[1:], strict=True))
        residual = (y - x).abs().log1p()
        other_residual = (y - a).abs().log1p()
        context = residual.mean(1, keepdim=True).expand_as(residual)
        inputs = torch.stack((y.abs().log1p(), x.abs().log1p(), a.abs().log1p(), residual,
                              other_residual, (x - a).abs().log1p(), corr_x.real, corr_x.imag,
                              corr_a.real, context), dim=2)
        encoded = self.features(inputs.clamp(-8., 8.).flatten(0, 1))
        global_context = encoded.mean(-1, keepdim=True).expand_as(encoded)
        logits = self.weight(torch.cat((encoded, global_context), dim=1)).squeeze(1)
        return logits.unflatten(0, measured.shape[:2]).tanh() / 3.


class SpectralFrame(NamedTuple):
    local: PacketCoarse
    measured: torch.Tensor
    predicted: torch.Tensor
    alternative: torch.Tensor
    innovation: torch.Tensor
    gain: torch.Tensor
    band: torch.Tensor


class PosteriorFrame(NamedTuple):
    step: PosteriorLastStep
    alternative: torch.Tensor


class PracticalResidualPrecision(nn.Module):
    """Apply learned observation odds within the original native final update."""

    def __init__(self, model, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected full native reference')
        self.model = model
        self.anchor = anchor
        self.precision = ResidualPrecision()

    @torch.no_grad()
    def prepare(self, raw):
        local, posterior, plain, _ = native_coarse_frames(self.model, raw)
        if self.anchor == 1:
            measured, predicted, residual, gain, band = self.model.packet.gain.coefficients(
                local.measured, local.prior, static_band=True)
            measurement = self.model.physical.measure(posterior, reuse_innovation=True)
            alternative = (measurement.action(complex_iq(posterior.coarse)) * measurement.scale) / local.packet_scale
            alternative = alternative.reshape_as(local.measured) * local.rotation.conj() / local.scale
            alternative = torch.fft.fft(alternative, norm='ortho')
            return SpectralFrame(local, measured, predicted, alternative, residual, gain, band)
        step = self.model.physical.solve_prepared(posterior, reuse_innovation=True, return_last_step=True)
        alternate_measurement = step.measurement.action(plain / step.measurement.scale)
        return PosteriorFrame(step, alternate_measurement)

    def shifts(self, frame):
        if self.anchor == 1:
            return self.precision(frame.measured, frame.predicted, frame.alternative)
        return self.precision(frame.step.measurement.normalized[:, None], frame.step.predicted[:, None],
                              frame.alternative[:, None])

    def restore(self, frame, shift=None):
        if self.anchor == 1:
            gain = frame.gain if shift is None else (frame.gain + shift) / (1. + shift * frame.gain)
            update = torch.fft.ifft(.5 * gain * frame.band * frame.innovation, norm='ortho')
            local = frame.local
            result = (local.waveform + (update * local.rotation * local.scale).flatten(-2)) * local.packet_scale
            return result, torch.isfinite(result).all()
        last = frame.step
        m = last.measurement
        precision_shift = None if shift is None else 2. * shift[:, 0] / (1. - shift[:, 0])
        wave = reused_map(m.action, last.proposal, last.current, m.sigma[:, None], last.backprojected,
                          precision_shift=precision_shift, measurement_innovation=last.residual)
        result = m.scale * wave
        return result, last.valid & torch.isfinite(result).all()

    def readouts(self, raw):
        frame = self.prepare(raw)
        shift = self.shifts(frame)
        full, ok = self.restore(frame)
        uniform, valid = self.restore(frame, shift.mean((1, 2), keepdim=True))
        weighted, finite = self.restore(frame, shift)
        return full, uniform, weighted, ok & valid & finite

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        frame = self.prepare(raw)
        result, valid = self.restore(frame, self.shifts(frame))
        if not bool(valid):
            raise FloatingPointError('Invalid native residual-weighted recovery')
        return pair(result) if paired else result
