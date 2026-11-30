"""Use positive real spectral gains to weight observations inside R17."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


LIMIT = .125


class SpectralPrecision(nn.Module):
    def __init__(self, *, anchored):
        super().__init__()
        self.anchored = anchored
        self.net = nn.Sequential(nn.Conv1d(4,16,3,padding=1,padding_mode='circular'),nn.SiLU(),
                                 nn.Conv1d(16,2 if anchored else 1,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observed, predicted):
        signals = torch.stack((observed,predicted,observed-predicted),dim=1)
        spectra = torch.fft.fftshift(torch.fft.fft(signals,norm='ortho'),dim=-1).unbind(1)
        y,p,_ = spectra
        power = torch.stack([z.abs().square() for z in spectra],dim=1)
        scale = power[:,0].mean(-1,keepdim=True).clamp_min(1e-8)
        coherent = (y*p.conj()).real/(power[:,0]+power[:,1]+.01*scale)
        features = torch.cat(((power/scale[:,None]).log1p(),coherent[:,None]),dim=1)
        pooled = self.net(F.adaptive_avg_pool1d(features,24))
        precision = 1.+.6*F.interpolate(pooled[:,:1],size=y.shape[-1],mode='linear',align_corners=False)[:,0].tanh()
        weight = torch.fft.ifftshift(precision,dim=-1)
        fraction = .5*pooled[:,1].mean(-1,keepdim=True).tanh() if self.anchored else None
        return weight,fraction


class ObservationWeightedAction:
    """Expose the weighted adjoint A*W used by the normal equations."""

    def __init__(self, action, weight):
        self.action = action
        self.delta = weight-1.

    def __call__(self, value):
        return self.action(value)

    def adjoint(self, residual):
        correction = torch.fft.ifft(torch.fft.fft(residual)*self.delta)
        return self.action.adjoint(residual+correction)


def posterior(physical, gain, raw, dataset):
    if dataset=='lora':
        from experiments.pamf_lora_main.w24_native_dura import capture_scale

        scale = capture_scale(raw)
        observed = raw/scale
        received = pair(observed)
        coarse,action,variance = physical.estimate(received)
        priors = physical.priors
    else:
        observed = raw
        received = pair(raw)
        sensor = physical.r17.frozen
        coarse = sensor.coarse(received)
        action,variance = sensor.estimator(received,coarse)
        priors = physical.r17.prior
    weight,fraction = gain(observed,action(complex_iq(coarse)))
    weighted = ObservationWeightedAction(action,weight)
    current = coarse
    logvar = (variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,raw.shape[-1])
    for core in priors:
        initial = complex_iq(current)
        innovation = weighted.adjoint(observed-action(initial))
        feature = pair(innovation)
        feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = coarse + SCALE*core(torch.cat((received,coarse,current,feature,logvar),dim=1))
        current = pair(reused_map(weighted,complex_iq(prior),initial,variance[:,None],innovation))
    wave = complex_iq(current)
    if dataset=='lora':
        wave = wave*scale
    if not bool(torch.isfinite(wave).all()):
        raise FloatingPointError('Nonfinite spectral likelihood solve')
    return wave,fraction


def precision_output(anchor, proposal, fraction):
    if fraction is None:
        changed = (proposal!=anchor).any(-1)
        return proposal,changed.to(anchor.real.dtype)
    edit = fraction*(proposal-anchor)
    budget = LIMIT*torch.linalg.vector_norm(anchor,dim=-1,keepdim=True)
    length = torch.linalg.vector_norm(edit,dim=-1,keepdim=True)
    effective = (length/budget.clamp_min(1e-12)).clamp(max=1.)
    wave = anchor+edit*(budget/length.clamp_min(1e-12)).clamp(max=1.)
    return wave,torch.where((wave!=anchor).any(-1),effective.flatten(),0.)
