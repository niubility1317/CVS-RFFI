"""Modulate an existing innovation with real gains from frozen R07 evidence."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_first_stage import variance_feature
from experiments.pamf_lora_main.dura_real_gain_native_conditioning import lora_coordinates
from experiments.pamf_lora_main.w24_native_dura import capture_scale
from experiments.pamf_r46_cuda_graph.program import StaticAction,weighted_map
from experiments.pamf_restoration.models import complex_iq,pair


GAIN_RANGE=.35


class EvidenceGain(nn.Module):
    """A positive multiplier of an existing complex spectrum."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(5,24,5,padding=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=4,dilation=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,1,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def spectral_change(self,residual,backprojection):
        spectra=torch.fft.fft(torch.stack((residual,backprojection),dim=2),norm='ortho')
        measured,physical=spectra.unbind(2)
        power=spectra.abs().square()
        floor=.01*power.mean((1,2,3),keepdim=True).clamp_min(1e-10)
        relative=power/(100*floor)
        cross=measured*physical.conj()
        normalized=cross/(power.sum(2)+floor[:,:,0])
        shared=relative[:,:,1].mean(1,keepdim=True).expand_as(relative[:,:,1])
        features=torch.cat((relative.log1p(),normalized.real.unsqueeze(2),normalized.imag.unsqueeze(2),
                            shared.log1p().unsqueeze(2)),dim=2)
        change=GAIN_RANGE*self.net(features.flatten(0,1))[:,0].reshape_as(measured.real).tanh()
        return change,physical

    def forward(self,residual,backprojection,*,direction=None):
        change,physical=self.spectral_change(residual,backprojection)
        basis=physical if direction is None else torch.fft.fft(direction,norm='ortho')
        return torch.fft.ifft(change*basis,norm='ortho')


def lora_restore(legacy,sensor,gain,wave):
    with torch.no_grad():
        anchor,residual,coordinate,edit=lora_coordinates(legacy,wave,return_edit=True)
        scale=capture_scale(wave)
        observed=wave/scale
        _,action,_=sensor.estimate(pair(observed))
        physical=action.adjoint(observed-action(anchor/scale))*scale
        physical=physical.unflatten(-1,(8,1024))/coordinate
    delta=gain(residual,physical,direction=edit)
    return anchor+(delta*coordinate).flatten(1),anchor


class WiSigContext(NamedTuple):
    coarse: torch.Tensor
    action: object
    variance: torch.Tensor
    innovation: torch.Tensor


@torch.no_grad()
def wisig_context(sensor,observed):
    coarse,action,variance=sensor.estimate(pair(observed))
    innovation=action.adjoint(observed-action(complex_iq(coarse)))
    return WiSigContext(coarse,action,variance,innovation)


@torch.no_grad()
def source_context_cache(sensor,waves):
    chunks=[]
    for part in waves.split(128):
        coarse,action,variance,innovation=wisig_context(sensor,part)
        chunks.append((coarse,action.kernel,action.main,action.image,variance,innovation))
    fields=tuple(torch.cat(x) for x in zip(*chunks,strict=True))

    def select(indices):
        coarse,kernel,main,image,variance,innovation=(t.index_select(0,indices) for t in fields)
        return WiSigContext(coarse,StaticAction(kernel,main,image),variance,innovation)

    return select


def wisig_restore(priors,gain,observed,state,*,use_gain=True):
    coarse,action,variance,innovation=state
    current=complex_iq(coarse)
    received=pair(observed)
    logvar=variance_feature(variance,observed.shape[-1])
    expanded=variance[:,None].expand_as(observed.real)
    for index,core in enumerate(priors):
        if index:
            innovation=action.adjoint(observed-action(current))
        elif use_gain:
            delta=gain((observed-current)[:,None],innovation[:,None])[:,0]
            innovation=innovation+delta
        feature=pair(innovation)
        feature=feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior=complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        current=weighted_map(action,observed,prior,expanded,initial=current)
        if index==0:
            first=current
    return current,first
