"""Apply learned real spectral edits within an estimated channel residual budget."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


EDIT_BUDGET = .12
NOISE_BUDGET = .02


def limited_step(residual, projected_edit, allowance):
    """Largest allowed step in [0, 1] for a squared residual increase of at most allowance."""
    curvature = real_dot(projected_edit, projected_edit)
    slope = real_dot(residual, projected_edit)
    discriminant = (slope.square() + curvature * allowance).clamp_min(1e-30).sqrt()
    direct = (discriminant + slope) / curvature.clamp_min(1e-20)
    stable = allowance / (discriminant - slope).clamp_min(1e-20)
    upper = torch.where(slope < 0., stable, direct)
    return torch.where(curvature > 1e-20, upper.clamp(0., 1.), 1.)


class ProjectedOutput(nn.Module):
    """Train two real frequency gains with the physical operator of the same packet."""
    def __init__(self, original, anchor):
        super().__init__()
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected a fixed source-qualified restoration anchor')
        self.original = original
        self.anchor = anchor
        self.head = nn.Sequential(nn.Conv1d(6,48,5,padding=2,padding_mode='circular'), nn.SiLU(),
                                  nn.Conv1d(48,32,3,padding=1,padding_mode='circular'), nn.SiLU(),
                                  zero_output(nn.Conv1d(32,2,1)))

    def recover(self, raw):
        local, _ = self.original.packet(raw)
        physical = self.original.physical
        scale = rms(raw).pow(physical.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = physical.coarse(received)
        action, sigma = physical.estimator(received,coarse,variance_from_minimum=physical.variance_from_minimum)
        variance = sigma[:, None].expand_as(observed.real)
        logvar = variance.log().clamp(-16, 4)[:, None] / 8
        posterior = complex_iq(coarse)
        for prior in physical.priors:
            innovation = pair(action.adjoint(observed - action(posterior)))
            innovation = innovation / (innovation.square().mean((1,2),keepdim=True) + 1e-6).sqrt()
            proposal = coarse + SCALE * prior(torch.cat((received, coarse, pair(posterior), innovation, logvar),1))
            posterior = weighted_map(action, observed, complex_iq(proposal), variance, steps=2, initial=posterior)

        native_local = local / scale
        anchor, other = (native_local, posterior) if self.anchor == 'real_gain' else (posterior, native_local)
        residual = observed - action(anchor)
        direction = other - anchor
        physical_edit = action.adjoint(residual)
        spectra = torch.fft.fft(torch.stack((anchor, observed, direction, physical_edit),dim=1), norm='ortho')
        power = F.adaptive_avg_pool1d(spectra.abs().square(),32)
        relative = (power / power.mean(-1,keepdim=True).clamp_min(1e-12)).log1p()
        reference = spectra[:, :1]
        cross = (reference.conj() * spectra[:, 2:]).real
        energy = (power[:, :1] * power[:, 2:]).clamp_min(1e-24).sqrt()
        correlation = (F.adaptive_avg_pool1d(cross,32) / energy).clamp(-1.,1.)
        band_gain = self.head(torch.cat((relative,correlation),dim=1))
        gain = .5 * F.interpolate(band_gain,size=observed.shape[-1],mode='linear',align_corners=False).tanh()
        edit = torch.fft.ifft((gain*spectra[:, 2:]).sum(1),norm='ortho')
        cap = (EDIT_BUDGET * anchor.norm(dim=1,keepdim=True)
               / edit.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        edit = cap * edit
        allowance = NOISE_BUDGET * sigma * observed.shape[-1]
        step = limited_step(residual, action(edit), allowance)
        # Keep the exact inherited native branch when the edit is zero.
        native_posterior = scale * posterior
        native_anchor = local if self.anchor == 'real_gain' else native_posterior
        return native_anchor + scale * step[:, None] * edit, local, native_posterior, step[:, None]

    def forward(self, received, *, return_parts=False, routing='channel_projected'):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        if (received.ndim != 2 or received.shape[-1] not in (256,8192)
                or received.dtype != torch.complex64 or not len(received)):
            raise ValueError('Expected the registered native complex64 sample grid')
        if routing != 'channel_projected':
            raise ValueError('Expected channel-projected native output')
        fused, real_gain, posterior, step = self.recover(received)
        outputs = (fused, real_gain, posterior)
        if paired:
            outputs = tuple(pair(x) for x in outputs)
        return (*outputs, step) if return_parts else outputs[0]
