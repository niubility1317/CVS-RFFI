"""Refine the R02 input to R07 using real per-frequency gains."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_first_stage import variance_feature
from experiments.pamf_lora_main.w24_native_dura import capture_scale
from experiments.pamf_r46_cuda_graph.program import weighted_map
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


class CoarseRealGain(nn.Module):
    def __init__(self, *, anchored):
        super().__init__()
        self.anchored = anchored
        self.net = nn.Sequential(
            nn.Conv1d(5,24,5,padding=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=4,dilation=2,padding_mode='circular'),nn.SiLU(),
            nn.Conv1d(24,2 if anchored else 1,3,padding=1,padding_mode='circular'),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observed, coarse, reference, *, bin_count):
        signals = torch.stack((observed,coarse,reference-coarse),dim=1)
        spectra = torch.fft.fft(signals.unflatten(-1,(-1,bin_count)).transpose(1,2),norm='ortho')
        measured,initial,direction = spectra.unbind(2)
        power = spectra.abs().square()
        scale = power[:,:,:1].mean((1,3),keepdim=True).clamp_min(1e-8)
        relative = (power/scale).log1p()
        correction = measured-initial
        alignment = (correction*direction.conj()).real/(correction.abs().square()+direction.abs().square()+.02*scale[:,:,0])
        common = relative[:,:,2].mean(1,keepdim=True).expand_as(alignment)
        features = torch.cat((relative,alignment.unsqueeze(2),common.unsqueeze(2)),dim=2)
        prediction = self.net(features.flatten(0,1)).unflatten(0,direction.shape[:2])
        delta = torch.fft.ifft(.65*prediction[:,:,0].tanh()*direction,norm='ortho').flatten(1)
        mix = .5*prediction[:,:,1].mean((1,2)).tanh().unsqueeze(-1) if self.anchored else None
        return coarse+delta,mix


class Recovery(NamedTuple):
    waveform: torch.Tensor
    first: torch.Tensor
    anchor: torch.Tensor | None
    observed: torch.Tensor
    scale: torch.Tensor | float
    variance: torch.Tensor
    action: object


def trainable_groups(sensor, priors, gain):
    """Keep R02 and the later prior weights frozen."""
    modules=(sensor.estimator.core.out,sensor.estimator.global_head,priors[0],gain)
    for module in modules:
        module.requires_grad_(True)
    return modules


def recover(sensor, priors, gain, raw, *, legacy=None, coarse=None, use_gain=True):
    lora = legacy is not None
    scale = capture_scale(raw) if lora else 1.
    observed = raw/scale
    received = pair(observed)
    with torch.no_grad():
        if coarse is None:
            coarse = sensor.coarse(received)
        anchor = legacy(raw) if lora else None
    current_anchor = anchor/scale if lora else None
    evidence = current_anchor if lora else observed
    refined,mix = gain(observed,complex_iq(coarse),evidence,bin_count=1024 if lora else 256)
    if use_gain:
        coarse = pair(refined)
    action,variance = sensor.estimator(received,coarse)
    current = current_anchor if lora else complex_iq(coarse)
    core_path = (priors[0],priors[-1]) if lora else priors
    logvar = variance_feature(variance,raw.shape[-1])
    expanded = variance.unsqueeze(-1).expand_as(observed.real)
    stages=[]
    for core in core_path:
        innovation = action.adjoint(observed-action(current))
        feature = pair(innovation)
        feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        if lora:
            current = reused_map(action,prior,current,variance.unsqueeze(-1),innovation)
        else:
            current = weighted_map(action,observed,prior,expanded,initial=current)
        stages.append(current)
    if lora:
        edit = mix*(current-current_anchor)
        budget = .125*current_anchor.norm(dim=-1,keepdim=True)
        bounded = edit*(budget/edit.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        waveform = anchor+bounded*scale
    else:
        waveform = current
    return Recovery(waveform,stages[0]*scale,anchor,observed,scale,variance,action)


def source_channel_loss(result, clean):
    """Fit the forward action to lawful IQ pairs, with a detached variance target."""
    count=len(clean)
    reference=torch.cat((clean,clean))/result.scale
    error=(result.action(reference)-result.observed).abs().square().mean(-1)
    noise=(.5*error.detach()).clamp(1e-7,1.).log()
    variance_loss=F.smooth_l1_loss(result.variance.log(),noise)
    # Clean and perturbed inputs share the same transmit-side reference.
    return .05*(error[:count].mean()+error[count:].mean())+.015*variance_loss
