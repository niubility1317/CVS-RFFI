"""Fit received-domain interference suppression before the fixed native inverse."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ROUTING
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


FFT_SIZE = 64
HOP = 32
BANDS = 8
MAX_GAIN = .40
MAX_EDIT = .15
CHANNELS = 6


def analysis(wave, window):
    return torch.stft(wave, FFT_SIZE, HOP, window=window, normalized=True,
                      onesided=False, return_complex=True)


def synthesis(spectrum, window, length):
    return torch.istft(spectrum, FFT_SIZE, HOP, window=window, normalized=True,
                       onesided=False, return_complex=True, length=length)


def bands(values):
    return values.unflatten(1, (BANDS, FFT_SIZE // BANDS))


def band_power(x):
    return bands(x.abs().square()).mean(2)


def orthogonal_to(residual, reference):
    """Remove the component coherent with the forecast, band by band and frame by frame."""
    residual, reference = bands(residual), bands(reference)
    alignment = (reference.conj() * residual).sum(2, keepdim=True)
    scale = reference.abs().square().sum(2, keepdim=True).clamp_min(1e-9)
    return (residual - (alignment / scale) * reference).flatten(1, 2)


class NoiseGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(CHANNELS, 24, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                    zero_output(nn.Conv2d(24, 1, 1)))

    def forward(self, features):
        return MAX_GAIN * torch.sigmoid(self.layers(features).squeeze(1) - 3.)


class NativeRecoveryEvidence(nn.Module):
    def __init__(self, original, anchor):
        super().__init__()
        original.eval().requires_grad_(False)
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected the registered frozen real-gain or R17 native inverse')
        self.packet = original.packet
        physical = original.physical
        self.coarse, self.estimator = physical.coarse, physical.estimator
        self.priors = None if anchor == 'real_gain' else physical.priors
        if self.priors is not None and len(self.priors) != 3:
            raise ValueError('The full original three-stage R17 is required')
        self.register_buffer('scale_exponent', torch.as_tensor(physical.scale_exponent).detach().clone())
        self.register_buffer('variance_from_minimum', torch.as_tensor(physical.variance_from_minimum).detach().clone())
        self.register_buffer('clean_limit', torch.zeros(()))
        self.register_buffer('width', torch.ones(()))

    def observation(self, raw):
        scale = rms(raw).pow(self.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = self.coarse(received)
        action, variance = self.estimator(received, coarse, variance_from_minimum=self.variance_from_minimum)
        severity = (variance / observed.abs().square().mean(-1).clamp_min(1e-10)).log()
        return scale, observed, received, coarse, action, variance, severity

    def source_severity(self, raw):
        return self.observation(raw)[-1]

    def posterior(self, observed, received, coarse, action, variance):
        current = complex_iq(coarse)
        noise = variance.log().clamp(-16., 4.)[:, None, None].expand(-1, 1, current.shape[-1]) / 8.
        for prior in self.priors:
            innovation = action.adjoint(observed - action(current))
            feature = pair(innovation)
            feature = feature / (feature.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            center = complex_iq(coarse + SCALE * prior(torch.cat((received, coarse, pair(current), feature, noise), dim=1)))
            current = reused_map(action, center, current, variance[:, None], innovation)
        return current


class ObservedNoiseRecovery(NativeRecoveryEvidence):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.gain = NoiseGain()
        self.register_buffer('window', torch.hann_window(FFT_SIZE), persistent=False)

    def evidence(self, raw):
        obs = self.observation(raw)
        scale, observed, _, coarse, action, _, severity = obs
        local, _ = self.packet(raw)
        forecast_c, forecast_g = action(complex_iq(coarse)), action(local / scale)
        observed_s, coarse_s, gain_s = analysis(torch.stack((observed, forecast_c, forecast_g), dim=1).flatten(0, 1),
                                                 self.window).unflatten(0, (len(raw), 3)).unbind(1)
        reference = .5 * (coarse_s + gain_s)
        innovation = orthogonal_to(observed_s - reference, reference)
        energy = band_power(observed_s).mean((1, 2), keepdim=True).clamp_min(1e-8)
        activation = ((severity - self.clean_limit) / self.width).clamp(0., 1.)[:, None, None]
        power = [(band_power(x) / energy).log1p() for x in (observed_s, reference, innovation, coarse_s - gain_s)]
        coherence = bands((coarse_s.conj() * gain_s).real).mean(2)
        both = (band_power(coarse_s) * band_power(gain_s)).clamp_min(1e-16).sqrt()
        features = torch.stack((*power, (coherence / both).clamp(-1., 1.), activation.expand_as(power[0])), dim=1)
        return obs, local, observed_s, reference, features, innovation, activation

    def training_statistics(self, raw, clean):
        obs, _, observed_s, reference, features, innovation, activation = self.evidence(raw)
        scale, observed, _, _, action, _, _ = obs
        reference_noise = orthogonal_to(observed_s - analysis(action(clean / scale), self.window), reference)
        baseline = observed.abs().square().mean(1).clamp_min(1e-8)[:, None, None]
        basis = bands(innovation) * activation.unsqueeze(2)
        correlation = (basis.conj() * bands(reference_noise)).real.mean(2) / baseline
        power = basis.abs().square().mean(2) / baseline
        return features, correlation, power

    def recover(self, raw, *, controls=True):
        obs, local, _, _, features, innovation, activation = self.evidence(raw)
        scale, observed, received, coarse, action, variance, _ = obs
        gain = self.gain(features) * activation
        spectrum = (bands(innovation) * gain.unsqueeze(2)).flatten(1, 2)
        delta = synthesis(spectrum, self.window, raw.shape[-1])
        cap = MAX_EDIT * observed.norm(dim=-1, keepdim=True)
        delta = delta * (cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        active = activation.flatten() > 0
        if self.priors is None:
            anchor = local
            output, _ = self.packet(raw - scale * delta)
        else:
            output = scale * self.posterior(observed - delta, received, coarse, action, variance)
            if not controls:
                return output
            anchor = scale * self.posterior(observed, received, coarse, action, variance)
        output = torch.where(active[:, None], output, anchor)
        if not controls:
            return output
        return output, local, anchor, (delta.norm(dim=-1) / observed.norm(dim=-1).clamp_min(1e-12))[:, None]

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = self.priors is not None
        if paired:
            if received.ndim != 3 or received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig IQ [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
        if not len(received) or routing != ROUTING:
            raise ValueError('Expected a nonempty registered native readout')
        output = self.recover(received, controls=return_parts)
        if not return_parts:
            return pair(output) if paired else output
        restored, local, anchor, dose = output
        waves = (restored, local, anchor)
        if paired:
            waves = tuple(pair(wave) for wave in waves)
        return (*waves, dose)


def observation_loss(net, features, correlation, power):
    gain = net(features.flatten(0, 1)).unflatten(0, features.shape[:2])
    error = (gain.square() * power - 2. * gain * correlation).mean((2, 3))
    # (mean + absolute view disagreement) is a fixed worst-view emphasis on the same packet.
    pair_loss = error[:2].mean(0) + .25 * (error[0] - error[1]).abs()
    return pair_loss.mean() + 2. * error[2].mean()
