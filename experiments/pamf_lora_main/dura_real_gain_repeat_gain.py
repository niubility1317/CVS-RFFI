"""Restore with local and same-packet repeat evidence from frozen DURA."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_evidence_gain import wisig_context,wisig_restore
from experiments.pamf_lora_main.dura_real_gain_native_conditioning import lora_coordinates
from experiments.pamf_lora_main.w24_native_dura import capture_scale
from experiments.pamf_restoration.models import pair


MAX_PACKET_EDIT=.08


class Prepared(NamedTuple):
    anchor: torch.Tensor
    coordinate: torch.Tensor
    descriptor: torch.Tensor
    directions: torch.Tensor


def repeat_direction(reference,innovation):
    """Transport other blocks' innovation into each block's observed phase."""
    unit=reference/reference.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    coherence=unit@unit.conj().transpose(-2,-1)
    offdiag=~torch.eye(reference.shape[1],device=reference.device,dtype=torch.bool)
    weight=coherence.abs().square()*offdiag
    transport=coherence/coherence.abs().clamp_min(1e-8)
    return ((weight*transport)@innovation)/weight.sum(-1,keepdim=True).clamp_min(1.)


def describe(anchor,residual,backprojected,local,shared,coordinate):
    spectra=torch.fft.fft(torch.stack((residual,backprojected,local,shared),dim=2),norm='ortho')
    measured,physical,_,common=spectra.unbind(2)
    powers=spectra.abs().square()
    energy=powers[:,:,:2].mean((1,2,3),keepdim=True).clamp_min(1e-10)
    agree=(physical.conj()*common).real/(physical.abs().square()+common.abs().square()+.01*energy[:,:,0])
    fit=(measured.conj()*physical).real/(measured.abs().square()+physical.abs().square()+.01*energy[:,:,0])
    descriptor=torch.cat(((powers/energy).log1p(),agree.unsqueeze(2),fit.unsqueeze(2)),dim=2)
    return Prepared(anchor,coordinate,descriptor,spectra[:,:,2:])


class RepeatGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(6,32,5,padding=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(32,32,5,padding=4,dilation=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(32,2,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,prepared,*,isolate=False):
        anchor,coordinate,descriptor,directions=prepared
        gain=.5*self.net(descriptor.flatten(0,1)).unflatten(0,descriptor.shape[:2]).tanh()
        projected=gain*directions
        corrections=projected.sum(2)
        # Use the same learned weights and descriptors for the local-only readout.
        spectra=(corrections,projected[:,:,0]) if isolate else (corrections,)
        results=[]
        for spectrum in spectra:
            delta=(coordinate*torch.fft.ifft(spectrum,norm='ortho')).flatten(1)[:,:anchor.shape[-1]]
            budget=MAX_PACKET_EDIT*anchor.norm(dim=-1,keepdim=True)
            cap=(budget/delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            results.append(anchor+cap*delta)
        return tuple(results) if isolate else results[0]


@torch.no_grad()
def prepare_lora(legacy,sensor,wave):
    anchor,residual,coordinate,local=lora_coordinates(legacy,wave,return_edit=True)
    scale=capture_scale(wave)
    observed=wave/scale
    _,action,_=sensor.estimate(pair(observed))
    innovation=action.adjoint(observed-action(anchor/scale))*scale
    backprojected=innovation.unflatten(-1,(8,1024))/coordinate
    reference=anchor.unflatten(-1,(8,1024))/coordinate
    shared=repeat_direction(reference,backprojected)
    return describe(anchor,residual,backprojected,local,shared,coordinate)


@torch.no_grad()
def prepare_wisig(model,wave):
    state=wisig_context(model.frozen,wave)
    anchor,_=wisig_restore(model.prior,None,wave,state,use_gain=False)
    innovation=state.action.adjoint(wave-state.action(anchor))

    def blocks(z):
        return F.pad(z,(0,4)).unflatten(-1,(13,20))

    reference,residual,physical=(blocks(x) for x in (anchor,wave-anchor,innovation))
    # The registered 25 MHz prefix has a 20-sample repetition at 80:160.
    shared=torch.zeros_like(physical)
    shared[:,4:8]=repeat_direction(reference[:,4:8],physical[:,4:8])
    coordinate=anchor.real.new_ones((len(anchor),1,1))
    return describe(anchor,residual,physical,physical,shared,coordinate)


@torch.no_grad()
def source_cache(model,waves):
    chunks=[prepare_wisig(model,block) for block in waves.split(128)]
    return Prepared(*(torch.cat(parts) for parts in zip(*chunks,strict=True)))
