"""Constrain a real spectral update by each half of the DURA observation."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


BANDS = 32
RELATIVE_LIMIT = .10


def power(signal):
    return signal.abs().square()


def accepted_dose(residual, change, *, blocks):
    """Largest step in [0, 1] that does not increase residual energy in any block."""
    residual = residual.unflatten(-1, (blocks, -1))
    change = change.unflatten(-1, (blocks, -1))
    quadratic = power(change).sum(-1)
    linear = 2 * (residual.conj() * change).real.sum(-1)
    denominator = torch.where(quadratic > 0, quadratic, torch.ones_like(quadratic))
    bound = torch.where(quadratic > 0, (linear / denominator).clamp(0., 1.), 1.)
    return bound.amin(-1, keepdim=True)


class BlockProjectedRecovery(nn.Module):
    """Learn real gains for the anchor, R07 innovation and native real-gain edit."""

    def __init__(self, original, *, posterior_anchor):
        super().__init__()
        self.packet = original.packet.eval().requires_grad_(False)
        physical = original.physical.eval().requires_grad_(False)
        self.coarse, self.estimator = physical.coarse, physical.estimator
        self.scale_exponent = physical.scale_exponent
        self.variance_from_minimum = physical.variance_from_minimum
        self.posterior = physical if posterior_anchor else None
        self.gain = nn.Sequential(
            nn.Conv1d(7, 32, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            zero_output(nn.Conv1d(32, 3, 1)),
        )

    @torch.no_grad()
    def evidence(self, raw):
        local, _ = self.packet(raw)
        reference = local if self.posterior is None else self.posterior(raw)[0]
        scale = rms(raw).pow(self.scale_exponent)
        received, anchor = raw / scale, reference / scale
        observation = pair(received)
        coarse = self.coarse(observation)
        action, _ = self.estimator(observation, coarse, variance_from_minimum=self.variance_from_minimum)
        residual = received - action(anchor)
        innovation = action.adjoint(residual)
        norm = anchor.norm(dim=-1, keepdim=True) / innovation.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        signals = torch.stack((anchor, innovation * norm, local / scale - received))
        spectra = torch.fft.fft(signals.movedim(0, 1), norm='ortho')
        band = partial(F.avg_pool1d, kernel_size=raw.shape[-1] // BANDS)
        energies = band(power(spectra))
        size = energies[:, :1].mean(-1, keepdim=True).clamp_min(1e-10)
        cross = spectra[:, :1].conj() * spectra[:, 1:]
        coherence = band(torch.cat((cross.real, cross.imag), dim=1)) / size
        features = torch.cat(((energies / size).log1p(), coherence.asinh()), dim=1)
        return reference, scale, residual, action, spectra, features

    def recover(self, raw, *, controls=False):
        reference, scale, residual, action, spectra, features = self.evidence(raw)
        gains = .25 * self.gain(features).tanh()
        gains = F.interpolate(gains, size=raw.shape[-1], mode='linear', align_corners=False)
        delta = torch.fft.ifft((gains * spectra).sum(1), norm='ortho')
        cap = RELATIVE_LIMIT * (reference / scale).norm(dim=-1, keepdim=True)
        delta = delta * (cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        change = action(delta)
        dose = accepted_dose(residual, change, blocks=2)
        proposal = delta * scale
        output = reference + dose * proposal
        if controls:
            global_dose = accepted_dose(residual, change, blocks=1)
            return output, reference, reference + global_dose * proposal, reference + proposal
        return output, reference, proposal, residual, change

    def forward(self, received):
        paired = self.posterior is not None
        if paired:
            if received.ndim != 3 or received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig IQ [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
        if not len(received):
            raise ValueError('Expected at least one received packet')
        output = self.recover(received)[0]
        return pair(output) if paired else output
