"""Add a soft prior along the native real-gain axis in the R17 MAP solve."""

import torch

from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery


class SpectralRadialPrior:
    """Real-linear positive-semidefinite precision with one axis per FFT bin."""

    def __init__(self, reference, strength):
        self.reference = reference
        spectrum = torch.fft.fft(reference, norm='ortho')
        self.direction = spectrum / spectrum.abs().clamp_min(1e-10)
        self.strength = strength

    def __call__(self, delta):
        spectrum = torch.fft.fft(delta, norm='ortho')
        radial = (self.direction.conj() * spectrum).real
        return torch.fft.ifft(self.strength * self.direction * radial, norm='ortho')


class DirectionalPriorRecovery(TrustedStageRecovery):
    def additional_prior(self, observed, local, action, sigma, trust):
        residual_power = (observed - action(local)).abs().square().mean(-1, keepdim=True)
        # The variance is per real coordinate. A badly explained anchor gets less precision.
        scale = 2 * sigma[:, None] / residual_power.clamp_min(1e-10)
        strength = trust[:, 0].clamp(0., 1.) * scale.clamp(max=1.)
        return SpectralRadialPrior(local, strength)


def without_directional_prior(model, received):
    return model.recover(received, enable_extra_prior=False)[0]
