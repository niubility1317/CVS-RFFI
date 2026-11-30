"""Use local repetition coherence to refine the native or synchronized IQ."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_joint_clock_model import JOINT_THRESHOLD, UnifiedJointClockRestorer
from experiments.pamf_lora_main.unified_sync_gain_model import advance, undo_ramp
from experiments.pamf_lora_main.unified_window_restorer import overlap_spectrum, window_spectrum


class ReplicaBasis(NamedTuple):
    anchor: torch.Tensor
    radial: torch.Tensor
    coherent: torch.Tensor
    profile: torch.Tensor
    scale: torch.Tensor
    period: torch.Tensor


def aligned_repetitions(iq):
    """Align available copies of the strongest observable repetition on the native grid."""
    width = iq.shape[-1]
    power = iq.abs().square()
    energy = F.pad(power.cumsum(dim=-1), (1, 0))
    cross = torch.fft.ifft(torch.fft.fft(iq, n=2 * width).abs().square(), dim=-1)
    lags = torch.arange(max(8, width // 128), width // 4 + 1, device=iq.device)
    support = (energy[:, width - lags] * (energy[:, -1:] - energy[:, lags])).clamp_min(1.e-8).sqrt()
    coherence = (cross[:, lags].abs() / support).clamp(max=1)
    index = (coherence * (1 - lags / width).sqrt()).argmax(dim=1)
    period = lags[index]
    repeat_quality = coherence.gather(1, index[:, None])
    correlation = cross.gather(1, period[:, None])
    rotation = (correlation / correlation.abs().clamp_min(1.e-6)).conj()

    offsets = torch.stack((-2 * period, -period, period, 2 * period), dim=1)
    positions = torch.arange(width, device=iq.device) + offsets[:, :, None]
    valid = (positions >= 0) & (positions < width)
    phases = torch.cat((rotation.conj().square(), rotation.conj(), rotation, rotation.square()), dim=1)
    others = iq[:, None].expand(-1, offsets.shape[1], -1).gather(2, positions.clamp(0, width - 1))
    aligned = others * phases[:, :, None] * valid
    return aligned, valid, repeat_quality, period


def nearby_replicas(iq):
    aligned, valid, repeat_quality, period = aligned_repetitions(iq)
    span = min(65, iq.shape[-1] // 16 + 1)
    measures = torch.cat(((aligned * iq[:, None].conj()).real, aligned.abs().square(),
                          iq.abs().square()[:, None] * valid), dim=1)
    local_cross, local_other, local_own = F.avg_pool1d(
        measures, span, stride=1, padding=span // 2, count_include_pad=False).chunk(3, dim=1)
    quality = (local_cross / (local_other * local_own).clamp_min(1.e-8).sqrt()).clamp(-1, 1)
    weights = (quality - .10).clamp_min(0) * valid
    replica = (weights * aligned).sum(1) / weights.sum(1).clamp_min(1.e-6)
    local = (2 * weights.amax(1)).clamp(max=1)
    trust = local * ((repeat_quality - .06) / .12).clamp(0, 1)
    return (replica - iq) * trust, trust, period


def receive_phase(raw):
    """A unit-magnitude coordinate from aligned repetitions of current IQ."""
    normalized = raw / raw.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    aligned, valid, quality, _ = aligned_repetitions(normalized)
    coverage = valid.sum(dim=1)
    consensus = (normalized + aligned.sum(dim=1)) / (1 + coverage)
    unit = consensus / consensus.abs().clamp_min(1.e-6)
    reliable = (quality >= .15) & (coverage >= 2) & (consensus.abs() >= .1)
    return torch.where(reliable, unit, 1.), reliable.float().mean(dim=1)


class UnifiedReplicaCoherenceRestorer(nn.Module):
    """Fuse receive-only repetition edits with the same clock backbone at either length."""

    def __init__(self):
        super().__init__()
        self.parent = UnifiedJointClockRestorer()
        self.gate = nn.Sequential(
            nn.Conv1d(7, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(24, 3, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([1.5, -.5, -.5]))

    def prepare(self, received):
        basis = self.parent.basis(received)
        local, strengths = self.parent.strength(basis.profile, basis.sync_state)
        native, synchronized, joint = self.parent.endpoints(basis, local, strengths)
        use_sync = joint[:, None] > JOINT_THRESHOLD
        anchor = torch.where(use_sync, synchronized, native)

        iq = received / basis.scale
        coherent, trust, period = nearby_replicas(iq)
        power = coherent.abs().square().mean(-1, keepdim=True)
        coherent = coherent * (.65 / power.clamp_min(1.e-8).sqrt()).clamp(max=1)
        edit_spectrum = window_spectrum(coherent, self.parent.spectral.window)
        magnitude = basis.spectrum.abs().square()
        gain_step = ((edit_spectrum * basis.spectrum.conj()).real
                     / (magnitude + .05 * magnitude.mean(-1, keepdim=True) + 1.e-6)).clamp(-.5, .5)
        radial = overlap_spectrum(basis.spectrum * gain_step, self.parent.spectral.window)

        def on_output_clock(edit):
            original = undo_ramp(edit, torch.zeros_like(basis.cycles), strengths[:, 1] * basis.phase)
            synced = advance(undo_ramp(edit, basis.cycles, basis.phase), basis.delay)
            return torch.where(use_sync, synced, original)

        radial, coherent = on_output_clock(radial), on_output_clock(coherent)
        trust = torch.where(use_sync, advance(trust, basis.delay), trust)
        normalized = anchor / basis.scale
        profile = torch.stack((normalized.abs().log1p(), trust, radial.abs().log1p(), coherent.abs().log1p(),
                               (radial * normalized.conj()).real, (coherent * normalized.conj()).real,
                               (normalized - iq).abs().log1p()), dim=1)
        return ReplicaBasis(anchor, radial, coherent, F.adaptive_avg_pool1d(profile, 64), basis.scale, period)

    def blend(self, basis):
        dose = F.interpolate(self.gate(basis.profile), size=basis.anchor.shape[-1],
                             mode='linear', align_corners=False).softmax(dim=1)
        _, radial, coherent = dose.unbind(1)
        adjustment = radial * basis.radial + coherent * basis.coherent
        return basis.anchor + basis.scale * adjustment, adjustment

    def forward(self, received):
        return self.blend(self.prepare(received))[0]
