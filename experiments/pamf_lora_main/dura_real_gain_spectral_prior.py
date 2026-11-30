"""DURA posterior with a frequency-dependent positive prior around an IQ anchor."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_restoration.models import complex_iq, pair


STRENGTH = {'lora':6.0,'wisig':1.0}


class SpectralAnchorPrior(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        self.strength = STRENGTH[dataset]
        self.net = nn.Sequential(
            nn.Conv1d(4,16,3,padding=1,padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(16,1,3,padding=1,padding_mode='circular'),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, anchor, difference, innovation):
        a,d,e = torch.fft.fftshift(torch.fft.fft(
            torch.stack((anchor,difference,innovation),dim=1),norm='ortho'),dim=-1).unbind(1)
        power = torch.stack([value.abs().square() for value in (a,d,e)],dim=1)
        reference = power[:,:1].mean(-1,keepdim=True).clamp_min(1e-8)
        alignment = (d*e.conj()).real/(power[:,1]+power[:,2]+.01*reference[:,0])
        features = torch.cat(((power/reference).log1p(),alignment[:,None]),dim=1)
        strength = self.net(F.adaptive_avg_pool1d(features,24)).tanh()
        diagonal = self.strength*(2*F.interpolate(strength,size=anchor.shape[-1],
                                                  mode='linear',align_corners=False)[:,0]).exp()
        return torch.fft.ifftshift(diagonal,dim=-1)


def map_update(action, prior, initial, anchor, variance, innovation, diagonal):
    """Two CG steps for the data term, DURA prior and spectral anchor penalty."""
    inverse_noise = variance[:,None].reciprocal()
    inverse_prior = 1./SCALE**2

    def tether(wave):
        return torch.fft.ifft(diagonal*torch.fft.fft(wave))

    residual = inverse_noise*innovation + inverse_prior*(prior-initial-tether(initial-anchor))
    direction = residual
    squared = real_dot(residual,residual)
    result = initial
    for step in range(2):
        normal = inverse_noise*action.adjoint(action(direction)) + inverse_prior*(direction+tether(direction))
        alpha = squared/real_dot(direction,normal).clamp_min(1e-20)
        result = result + alpha[:,None]*direction
        if step == 0:
            residual = residual - alpha[:,None]*normal
            following = real_dot(residual,residual)
            direction = residual + (following/squared.clamp_min(1e-20))[:,None]*direction
            squared = following
    return result


def restore(physical, spectral, raw, anchor, dataset):
    if dataset=='lora':
        from experiments.pamf_lora_main.w24_native_dura import capture_scale

        scale = capture_scale(raw)
        raw,anchor = raw/scale,anchor/scale
        received = pair(raw)
        coarse,action,variance = physical.estimate(received)
        priors = physical.priors
    else:
        received = pair(raw)
        sensor = physical.r17.frozen
        coarse = sensor.coarse(received)
        action,variance = sensor.estimator(received,coarse)
        priors = physical.r17.prior

    base = complex_iq(coarse)
    current = anchor
    innovation = action.adjoint(raw-action(current))
    diagonal = spectral(anchor,base-anchor,innovation)
    logvar = (variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,raw.shape[-1])
    for index, core in enumerate(priors):
        if index:
            innovation = action.adjoint(raw-action(current))
        feature = pair(innovation)
        feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        current = map_update(action,prior,current,anchor,variance,innovation,diagonal)
    if dataset=='lora':
        current = current*scale
    if not bool(torch.isfinite(current).all()):
        raise FloatingPointError('Nonfinite spectral-anchor posterior')
    return current


def packet_error(value, reference):
    return (value-reference).abs().square().mean(-1)/reference.abs().square().mean(-1).clamp_min(1e-8)


def source_loss(physical, spectral, clean, observed, bases, aperture, reader, dataset):
    observed_base,clean_base = bases
    recovered,clean_out = restore(physical,spectral,torch.cat((observed,clean)),
                                  torch.cat((observed_base,clean_base)),dataset).chunk(2)
    identity = packet_error(clean_out,clean_base).mean()
    feature_loss = identity.new_zeros(())
    if aperture is not None:
        clean_aperture,recovered_aperture,base_aperture = aperture(
            torch.cat((clean,recovered,observed_base))).chunk(3)
        with torch.no_grad():
            clean_feature = reader(clean_aperture)[1]
        feature_loss = 1.-F.cosine_similarity(reader(recovered_aperture)[1],clean_feature,dim=-1,eps=1e-6).mean()
        clean,recovered,observed_base = [torch.complex(value[:,:,0],value[:,:,1]).flatten(1)
                                         for value in (clean_aperture,recovered_aperture,base_aperture)]
    error = packet_error(recovered,clean)
    anchor_error = packet_error(observed_base,clean)
    spectra = torch.fft.fft(torch.stack((recovered,clean),dim=1),norm='ortho')
    power = spectra[:,1].abs().square()
    reference = power.mean(-1,keepdim=True).clamp_min(1e-8)
    weights = (power/reference).clamp(.25,4.).rsqrt()
    balanced = ((spectra[:,0]-spectra[:,1]).abs().square()*weights/reference).mean()
    return error.mean()+.5*balanced+.5*(error-anchor_error).relu().mean()+4*identity+2*feature_loss
