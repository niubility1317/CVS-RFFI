"""Condition a bounded real gain on DURA while retaining the measured residual direction."""

import torch
from torch import nn

from experiments.pamf_restoration.models import complex_iq, pair


MAX_EDIT = .125


class ConditionedRealGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6,24,5,padding=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,24,7,padding=6,dilation=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,1,3,padding=1,padding_mode='circular'),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base, residual, backprojection, stage_difference, coordinate):
        spectra = torch.fft.fft(torch.stack((residual,backprojection,stage_difference),dim=2),norm='ortho')
        direction = spectra[:,:,0]
        power = spectra.abs().square()
        scale = power.mean((1,2,3),keepdim=True).clamp_min(1e-8)
        relative = power/scale
        cross = (direction.conj().unsqueeze(2)*spectra[:,:,1:]).real/scale
        cross = cross/((1+relative[:,:,:1])*(1+relative[:,:,1:])).sqrt()
        shared = relative[:,:,0].mean(1,keepdim=True).expand_as(direction)
        features = torch.cat((relative.log1p(),cross,shared.log1p().unsqueeze(2)),dim=2)
        logits = self.net(features.flatten(0,1)).reshape_as(direction.real)
        gain = .5*logits/(1+logits.square()).sqrt()
        band = torch.arange(direction.shape[-1],device=direction.device)!=0
        delta = (coordinate*torch.fft.ifft(gain*band*direction,norm='ortho')).flatten(1)
        budget = MAX_EDIT*torch.linalg.vector_norm(base,dim=-1,keepdim=True)
        size = torch.linalg.vector_norm(delta,dim=-1,keepdim=True)
        return base+delta*(budget/size.clamp_min(1e-8)).clamp(max=1.)


def lora_coordinates(legacy, raw, *, return_edit=False):
    with torch.no_grad():
        packets = raw.unflatten(-1,(8,1024))
        framed,rotation,coherence,*_ = legacy.tracker.track(torch.stack((packets.real,packets.imag),dim=2))
        rms = framed.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
        observed = framed/rms
        edges = torch.cat((packets[...,:24],packets[...,-24:]),dim=-1)
    corrected = legacy.core(observed,coherence.unsqueeze(-1),rms,edges,reliability=None)[-1]
    coordinate = rotation*rms
    coarse = raw+.5*((corrected-observed)*rotation*rms).flatten(1)
    state = observed+.5*(corrected-observed)
    native_edit = legacy.core.innovation(observed,state)
    edit = (native_edit*rotation*rms).flatten(1)
    result = (coarse+edit,observed-state,coordinate)
    return (*result,native_edit) if return_edit else result


@torch.no_grad()
def lora_features(legacy, physical, raw):
    from experiments.pamf_lora_main.w24_native_dura import capture_scale

    anchor,residual,coordinate = lora_coordinates(legacy,raw)
    scale = capture_scale(raw)
    received = pair(raw/scale)
    r02,action,variance = physical.estimate(received)
    r17 = complex_iq(physical.unroll(received,r02,action,variance))*scale
    innovation = action.adjoint(raw/scale-action(anchor/scale))*scale
    return (anchor,residual,innovation.unflatten(-1,(8,1024))/coordinate,
            (r17-anchor).unflatten(-1,(8,1024))/coordinate,coordinate)


def wisig_features(student, raw):
    states,_,action,coarse = student.stage_outputs(pair(raw))
    first,anchor = (complex_iq(item) for item in states)
    innovation = action.adjoint(raw-action(anchor))
    residual = raw-complex_iq(coarse)
    inputs = (anchor,residual[:,None],innovation[:,None],(anchor-first)[:,None],1.)
    return inputs,first
