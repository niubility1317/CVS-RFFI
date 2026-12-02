"""Learn anchor-relative prior edits through the DURA normal operator."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, packet_observation, power
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import ROUTING
from experiments.pamf_lora_main.dura_real_gain_observed_noise import NativeRecoveryEvidence
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import MAX_PRIOR, WindowedRealPrior, limit_norm
from experiments.pamf_restoration.models import complex_iq, pair


STAGES = 2
CG_STEPS = 2
TILES = 8
NORMAL_RATIO_CAP = 4.
MAX_EDIT = .18
STAGE_TARGET_LIMIT = .14
PROPOSAL_WEIGHT = .35
COHERENCE_MINIMUM = .25
INITIAL_HEAD_STD = 1e-3


def normal_image(action, signal, ratio):
    return signal+ratio*action.adjoint(action(signal))


def shape_edit(action, proposal, ratio):
    """Two CG steps applied to the edit, with no absolute likelihood displacement."""
    estimate = torch.zeros_like(proposal)
    residual = direction = proposal
    squared = real_dot(residual,residual)
    for i in range(CG_STEPS):
        image = normal_image(action,direction,ratio)
        size = squared/real_dot(direction,image).clamp_min(1e-20)
        estimate = estimate+size[:,None]*direction
        if i+1 < CG_STEPS:
            residual = residual-size[:,None]*image
            update = real_dot(residual,residual)
            direction = residual+(update/squared.clamp_min(1e-20))[:,None]*direction
            squared = update
    return estimate


@torch.no_grad()
def source_target(clean, current, anchor, action, ratio):
    block = clean.unflatten(-1,(TILES,-1))
    start = current.unflatten(-1,(TILES,-1))
    alignment = (start*block.conj()).sum(-1,keepdim=True)
    phase = torch.where(alignment.abs()>1e-8,alignment/alignment.abs().clamp_min(1e-8),
                        torch.ones_like(alignment))
    norm = (start.norm(dim=-1,keepdim=True)*block.norm(dim=-1,keepdim=True)).clamp_min(1e-8)
    coherence = (alignment.abs()/norm).clamp(0.,1.)
    confidence = COHERENCE_MINIMUM+(1.-COHERENCE_MINIMUM)*coherence
    desired = (confidence*(phase*block-start)).flatten(1)
    desired = limit_norm(desired,anchor,STAGE_TARGET_LIMIT)
    desired = anchor+limit_norm(current+desired-anchor,anchor,MAX_EDIT)-current
    prior = normal_image(action,desired,ratio)
    return current+desired, prior


class InversePriorRecovery(NativeRecoveryEvidence):
    packet_observation = packet_observation

    def __init__(self, original, anchor):
        super().__init__(original,anchor)
        self.real_prior = WindowedRealPrior()
        # A nonzero RHS on the first pass gives the finite CG solve a training gradient.
        nn.init.normal_(self.real_prior.network[-1].weight,std=INITIAL_HEAD_STD)

    def stages(self, obs, action, *, shaped):
        ratio = (SCALE**2/obs.sigma[:,None]).clamp_max(NORMAL_RATIO_CAP)
        current = obs.anchor
        trajectory = []
        for _ in range(STAGES):
            innovation = action.adjoint(obs.received-action(current))
            proposed = self.real_prior(obs,current,innovation)-obs.anchor
            edit = shape_edit(action,proposed,ratio) if shaped else proposed
            following = obs.anchor+limit_norm(current+edit-obs.anchor,obs.anchor,MAX_EDIT)
            trajectory.append((current,proposed,following))
            current = following
        return current,trajectory,ratio

    def recover(self, raw, *, compare=True):
        obs,anchor = self.packet_observation(raw,return_native=True)
        action = Action(obs.kernel,obs.main,obs.image)
        low = raw if self.priors is not None else anchor
        active = obs.severity[:,None] > self.clean_limit
        shaped,_,_ = self.stages(obs,action,shaped=True)
        wave = torch.where(active,anchor+obs.scale*(shaped-obs.anchor),low)
        if not compare:
            return wave
        unshaped,_,_ = self.stages(obs,action,shaped=False)
        control = torch.where(active,anchor+obs.scale*(unshaped-obs.anchor),low)
        dose = (wave-anchor).norm(dim=-1,keepdim=True)/anchor.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return wave,control,anchor,dose

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = self.priors is not None
        shape, dtype = ((2,256),torch.float32) if paired else ((8192,),torch.complex64)
        if received.shape[1:]!=shape or received.dtype!=dtype or not len(received) or routing!=ROUTING:
            raise ValueError('Expected the registered nonempty native IQ batch')
        raw = complex_iq(received) if paired else received
        if not return_parts:
            result = self.recover(raw,compare=False)
            return pair(result) if paired else result
        wave,control,anchor,dose = self.recover(raw)
        result = (wave,control,anchor)
        return (*(pair(x) for x in result),dose) if paired else (*result,dose)


def training_loss(model, obs, clean):
    count = len(clean)
    practical = Observation(*(x[:2*count] for x in obs))
    action = Action(practical.kernel,practical.main,practical.image)
    _,trajectory,ratio = model.stages(practical,action,shaped=True)
    target = clean.repeat(2,1)/practical.scale
    energy = rms(target).square().squeeze(-1)
    risks = []
    for starting,prior,result in trajectory:
        desired,center = source_target(target,starting,practical.anchor,action,ratio)
        # The same proposal support bound used by WindowedRealPrior applies to the inverse label.
        center = limit_norm(center,practical.anchor,MAX_PRIOR)
        error = power(result-desired).mean(-1)
        displacement = power(prior-center).mean(-1)
        risks.append(((error+PROPOSAL_WEIGHT*displacement)/energy).unflatten(0,(2,count)))
    combined = .35*risks[0]+.65*risks[1]
    risk = .5*(combined.mean()+combined.amax(0).mean())
    return risk.new_zeros(()),risk
