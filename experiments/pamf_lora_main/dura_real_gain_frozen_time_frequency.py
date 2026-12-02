"""Short-time amplitude/phase recovery around the fixed native parent."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import zero_output


FFT_LEN, HOP = 64, 32


class SpectralContext(NamedTuple):
    parent: torch.Tensor
    gain_delta: torch.Tensor
    stage_delta: torch.Tensor
    innovation: torch.Tensor
    strength: torch.Tensor
    variance: torch.Tensor
    scale: torch.Tensor
    residual: torch.Tensor
    receive_power: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor

    def take(self, indices):
        return SpectralContext(*(x[indices] for x in self))


class FrozenTimeFrequencyIncrement(ObservationIncrement):
    """Use per-frame spectral corrections without updating base observation or priors."""

    def __init__(self, source):
        super().__init__(source)
        self.priors.requires_grad_(False)
        self.spectral = nn.Sequential(nn.Conv2d(8, 20, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(20, 20, 3, padding=(1, 2), dilation=(1, 2)), nn.SiLU(),
                                      zero_output(nn.Conv2d(20, 6, 1)))
        self.register_buffer('window', torch.hann_window(FFT_LEN).sqrt(), persistent=False)

    @torch.no_grad()
    def describe(self, context, action):
        first, parent, _ = super().refine(context, action)
        residual = context.observed - action(parent / context.scale)
        adjoint = action.adjoint(residual)
        return SpectralContext(parent, context.local * context.scale - parent, parent - first,
                               adjoint / rms(adjoint), context.strength, context.variance, context.scale, residual,
                               rms(context.observed).square().flatten(), context.kernel, context.main, context.image)

    def spectral_fields(self, x):
        scale = rms(x.parent)
        stacked = torch.stack((x.parent / scale, x.gain_delta / scale, x.stage_delta / scale, x.innovation), 1)
        spectrum = torch.stft(stacked.flatten(0, 1), FFT_LEN, HOP, window=self.window, center=True,
                              normalized=True, onesided=False, return_complex=True).unflatten(0, stacked.shape[:2])
        carrier, gain, stage, innovation = spectrum.unbind(1)
        phase = (carrier.conj() / carrier.abs().clamp_min(.03)).unsqueeze(1)
        aligned = spectrum[:, 1:] * phase
        variance = x.variance.log().clamp(-20, 4)[:, None, None].expand_as(carrier.real) / 8.
        features = torch.cat((carrier.abs().log1p().unsqueeze(1), aligned.real, aligned.imag, variance.unsqueeze(1)), 1)
        return scale, carrier, gain, stage, innovation, self.spectral(features).tanh()

    def apply_spectral_edit(self, x, fields, mute=()):
        scale, carrier, gain, stage, innovation, coefficients = fields
        if mute:
            coefficients = coefficients.clone()
            coefficients[:, mute] = 0.
        a, p, r, i, g, s = coefficients.unbind(1)
        polar_edit = (torch.polar(1. + .20 * a, .45 * p) - 1.) * carrier
        edit = polar_edit + .30 * torch.complex(r, i) * innovation + .35 * (g * gain + s * stage)
        recovered = torch.istft(edit, FFT_LEN, HOP, window=self.window, center=True, normalized=True,
                                onesided=False, return_complex=True, length=x.parent.shape[-1])
        allowance = .035 + .20 * x.strength
        bounded = recovered * (allowance / rms(recovered)).clamp_max(1.)
        return x.parent + scale * bounded

    def correct(self, x):
        return self.apply_spectral_edit(x, self.spectral_fields(x))

    def refine(self, context, action):
        description = self.describe(context, action)
        return description.parent, self.correct(description), context.anchor


def residual_consistency(description, restored):
    operator = Action(description.kernel, description.main, description.image)
    observed_delta = operator((restored - description.parent) / description.scale)
    prior_error = description.residual.abs().square().mean(-1)
    new_error = (description.residual - observed_delta).abs().square().mean(-1)
    excess = ((new_error - prior_error) / description.receive_power).relu()
    return .10 * excess.mean()
