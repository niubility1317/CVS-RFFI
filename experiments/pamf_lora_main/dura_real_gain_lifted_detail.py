"""Recover native multiscale detail while preserving the anchor's coarsest waveform."""

import math

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_observed_noise import NativeRecoveryEvidence
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ROUTING
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


LEVELS = 3
INPUT_CHANNELS = 11
CHANNELS = 24
MAX_EDIT = .18
CLEAN_SCALE = .15
LAGS = (1, 4, 16)
CLOSURE_WEIGHT = .35


def split(wave):
    even, odd = wave[..., ::2], wave[..., 1::2]
    return (even + odd) / math.sqrt(2), (odd - even) / math.sqrt(2)


def join(coarse, detail):
    return torch.stack((coarse - detail, coarse + detail), dim=-1).flatten(-2) / math.sqrt(2)


def block(incoming):
    return nn.Sequential(nn.Conv1d(incoming, CHANNELS, 5, padding=2), nn.SiLU(),
                         nn.Conv1d(CHANNELS, CHANNELS, 5, padding=2), nn.SiLU())


class DetailNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(INPUT_CHANNELS)
        self.context = nn.ModuleList(block(2 * CHANNELS) for _ in range(LEVELS))
        self.heads = nn.ModuleList(zero_output(nn.Conv1d(CHANNELS, 3, 1)) for _ in range(LEVELS))

    def forward(self, features, anchor):
        x = self.stem(features)
        levels = []
        for _ in range(LEVELS):
            x, detail = split(x)
            anchor, reference = split(anchor)
            levels.append((detail, reference))
        result = torch.zeros_like(anchor)
        for i, (detail, reference) in enumerate(reversed(levels)):
            x = self.context[i](torch.cat((x, detail), dim=1))
            gain, real, imag = self.heads[i](x).tanh().unbind(1)
            update = .35 * gain * reference + .15 * torch.complex(real, imag)
            result = join(result, update)
            if i + 1 < LEVELS:
                x = x.repeat_interleave(2, dim=-1)
        return result


def closure(wave, lag):
    """Local phase curvature invariant under a constant phase and a linear phase ramp."""
    unit = wave / (wave.abs() + .06 * rms(wave))
    middle = unit[:, lag:-lag].conj()
    return unit[:, 2 * lag:] * unit[:, :-2 * lag] * middle.square()


def risk_detail(candidate, reference, *, lags=LAGS):
    return sum((closure(candidate, lag) - closure(reference, lag)).abs().square().mean(1) for lag in lags) / len(lags)


class LiftedRecovery(NativeRecoveryEvidence):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.detail = DetailNet()

    def cues(self, raw):
        scale, observed, received, coarse, action, sigma, severity = self.observation(raw)
        local, _ = self.packet(raw)
        anchor = local if self.priors is None else scale * self.posterior(observed, received, coarse, action, sigma)
        innovation = scale * action.adjoint(observed - action(anchor / scale))
        return self.detail_cues(raw, local, anchor, scale * complex_iq(coarse), innovation, severity)

    def detail_cues(self, raw, local, anchor, coarse, innovation, severity):
        amplitude = rms(anchor)
        key = anchor.gather(1, anchor.abs().argmax(1, keepdim=True))
        phase = key / key.abs().clamp_min(1e-12)
        phase = torch.where(key.abs() > 1e-12, phase, torch.ones_like(phase))
        factor = phase * amplitude
        refs = (anchor, raw - anchor, coarse - anchor, local - anchor, innovation)
        iq = [pair(wave / factor) for wave in refs]
        severity_feature = ((severity / 8.).clamp(-3., 2.))[:, None, None].expand(-1, 1, raw.shape[-1])
        features = torch.cat((*iq, severity_feature), dim=1)
        confidence = ((severity - self.clean_limit) / self.width).clamp(0., 1.)
        limit = MAX_EDIT * (CLEAN_SCALE + (1. - CLEAN_SCALE) * confidence)
        return features, anchor, factor, limit[:, None], local

    def correct(self, features, anchor, factor, limit):
        edit = factor * self.detail(features, anchor / factor)
        base_norm = anchor.norm(dim=-1, keepdim=True)
        bounded = edit * (limit * base_norm / edit.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        return anchor + bounded

    def recover(self, raw):
        features, anchor, factor, limit, local = self.cues(raw)
        output = self.correct(features, anchor, factor, limit)
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, local, anchor, dose

    def forward(self, provided, *, return_parts=False, routing=ROUTING):
        paired = self.priors is not None
        if paired:
            if provided.ndim != 3 or provided.shape[1:] != (2, 256) or provided.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig IQ [B,2,256]')
            raw = complex_iq(provided)
        else:
            if provided.ndim != 2 or provided.shape[1:] != (8192,) or provided.dtype != torch.complex64:
                raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
            raw = provided
        if not len(raw) or routing != ROUTING:
            raise ValueError('Expected a nonempty registered native readout')
        output, local, anchor, dose = self.recover(raw)
        waves = (output, local, anchor)
        if paired:
            waves = tuple(pair(wave) for wave in waves)
        return (*waves, dose) if return_parts else waves[0]


def source_loss(output, clean, anchor):
    source = clean.expand_as(output)
    size = rms(clean).square()
    point = (output - source).abs().square().mean(-1) / size.squeeze(-1)
    invariance = (output[0] - output[1]).abs().square().mean(-1) / size.squeeze(-1)
    phase = risk_detail(output.flatten(0, 1), source.flatten(0, 1)).unflatten(0, output.shape[:2])
    core = point[:2] + CLOSURE_WEIGHT * phase[:2]
    paired_risk = .5 * core.mean() + .5 * core.amax(0).mean()
    intact_edit = (output[2] - anchor[2]).abs().square().mean(-1) / size.squeeze(-1)
    intact = point[2] + CLOSURE_WEIGHT * phase[2] + .5 * intact_edit
    return paired_risk + .25 * invariance.mean() + 2. * intact.mean()
