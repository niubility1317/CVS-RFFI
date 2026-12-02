"""Apply source-supervised real gains to R02 before the R17 solve."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import BANDS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_proposal_loss
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


GAIN_LIMIT = .20
PROJECTION_LOSS_WEIGHT = .35
CLEAN_PROJECTION_WEIGHT = .25


def pooled(values):
    return F.avg_pool1d(values, values.shape[-1] // BANDS)


class ProjectedCoarseRecovery(TrustedStageRecovery):
    """Keep the phase of R02 while correcting its amplitude before unrolling."""

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.coarse_gain = nn.Sequential(
            nn.Conv1d(7, 32, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            zero_output(nn.Conv1d(32, 1, 1)),
        )

    def condition_coarse(self, observed, coarse, local, action, trust, *, trace, sigma=None):
        coarse = complex_iq(coarse)
        innovation = action.adjoint(observed - action(coarse))
        spectra = torch.fft.fft(torch.stack((coarse, local, innovation), dim=1), norm='ortho')
        reference = spectra[:, :1]
        power = pooled(spectra.abs().square())
        relative = (power / power[:, :1].mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        products = reference.conj() * spectra[:, 1:]
        floor = (power[:, :1] * power[:, 1:]).clamp_min(1e-24).sqrt()
        real = (pooled(products.real) / floor).clamp(-1., 1.)
        imag = (pooled(products.imag) / floor).clamp(-1., 1.)
        gain = self.coarse_gain(torch.cat((relative, real, imag), dim=1)).tanh() * trust.clamp(0., 1.)
        correction = GAIN_LIMIT * F.interpolate(gain, size=coarse.shape[-1], mode='linear', align_corners=False)
        delta = torch.fft.ifft((correction * reference).squeeze(1), norm='ortho')
        return pair(coarse + delta), (reference, power[:, :1], gain) if trace else None


@torch.no_grad()
def source_projection_target(reference, power, source_clean, batch):
    clean_spectrum = torch.fft.fft(source_clean[:, None], norm='ortho')
    cross = pooled((reference.conj() * clean_spectrum).real)
    # Least-squares real multiplier on the original R02 spectral coordinate.
    target = ((cross - power) / (GAIN_LIMIT * power.clamp_min(1e-12))).clamp(-1., 1.)
    target[2 * batch:] = 0.
    weights = power / power.sum(-1, keepdim=True).clamp_min(1e-12)
    return target, weights


def projection_loss(reference, power, gain, source_clean, batch):
    target, weights = source_projection_target(reference, power, source_clean, batch)
    error = (F.smooth_l1_loss(gain, target, reduction='none') * weights).sum((1, 2))
    first, second, clean = error.reshape(3, batch)
    practical = .25 * (first + second) + .5 * torch.maximum(first, second)
    return PROJECTION_LOSS_WEIGHT * (practical.mean() + CLEAN_PROJECTION_WEIGHT * clean.mean())


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    wave = restored[0]
    proposals, scale, observed, action, sigma, _, coarse_trace, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    loss = source_proposal_loss(proposals, source_clean, observed, action, sigma, batch)
    loss = loss + projection_loss(*coarse_trace, source_clean, batch)
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
