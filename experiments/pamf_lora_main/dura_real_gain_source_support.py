"""Keep time-frequency corrections that agree across two permitted source draws."""

import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, power
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import source_loss
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import (
    BANDS, FFT_SIZE, MAX_EDIT, WindowedPriorRecovery, WindowedRealPrior,
    analysis, band_mean, limit_norm, synthesis, waveform_risk,
)
from experiments.pamf_restoration.models import zero_output


SUPPORT_FLOOR = .001
SUPPORT_WEIGHT = .45
PROPOSAL_WEIGHT = .50


class SupportedRealPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.proposal = WindowedRealPrior()
        self.confidence = nn.Sequential(
            nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            zero_output(nn.Conv2d(24, 1, 1)),
        )

    def forward(self, obs, current, innovation):
        return self.proposal(obs, current, innovation)

    def calibrate(self, wave, anchor, obs, action):
        window = self.proposal.window
        innovation = action.adjoint(obs.received-action(obs.anchor))
        innovation = innovation * (rms(anchor)/rms(innovation))
        received = obs.scale*obs.received
        fields = (anchor,wave-anchor,received-anchor,innovation)
        native = analysis(torch.stack(fields, dim=1).flatten(0,1), window).unflatten(0,(len(wave),len(fields)))
        energies = band_mean(power(native))
        reference = energies[:, :1]
        size = reference.mean((-1,-2),keepdim=True).clamp_min(1e-10)
        edit = native[:, 1:2]
        contexts = native[:, (0,2,3)]
        cross = band_mean((edit.conj()*contexts).real)
        denominator = (energies[:, 1:2]*energies[:, (0,2,3)]).clamp_min(1e-20).sqrt()
        coherence = (cross/denominator).clamp(-1.,1.)
        severity = (obs.severity[:,None,None,None]/8.).clamp(-3.,2.).expand(-1,1,*energies.shape[-2:])
        feature = torch.cat(((energies/size).log1p(),coherence,severity),dim=1)
        confidence = self.confidence(feature).squeeze(1).sigmoid()
        weighted = edit.squeeze(1)*confidence.repeat_interleave(FFT_SIZE//BANDS,dim=-2)
        delta = synthesis(weighted.contiguous(),window,anchor.shape[-1])
        return anchor+limit_norm(delta,anchor,MAX_EDIT),confidence,edit.squeeze(1),reference.squeeze(1)


@torch.no_grad()
def shared_support(edit, reference, anchor_power, count):
    """Use the smaller nonnegative least-squares dose for the same native tile."""
    power_by_band = band_mean(power(edit))
    agreement = band_mean((edit.conj()*reference).real)
    scale = anchor_power.mean((-1,-2),keepdim=True).clamp_min(1e-10)
    relative_power = power_by_band/scale
    per_view = (agreement/(power_by_band+SUPPORT_FLOOR*scale)).clamp(0.,1.)
    paired = per_view.unflatten(0,(2,count)).amin(0)
    # An empty edit in either draw does not provide a meaningful gain label.
    weight = relative_power.unflatten(0,(2,count)).amin(0)
    weight = weight/(.05+weight)
    return paired,weight


class SourceSupportRecovery(WindowedPriorRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = SupportedRealPrior()

    def practical_reads(self, obs, action):
        ungated = super().practical_solution(obs, action, coupled=True)
        anchor = obs.scale*obs.anchor
        candidate,gain,edit,anchor_power = self.real_prior.calibrate(ungated,anchor,obs,action)
        return candidate,ungated,gain,edit,anchor_power

    def recover(self, raw, *, compare=True):
        obs = self.packet_observation(raw)
        action = Action(obs.kernel,obs.main,obs.image)
        low = self.clean_solution(obs,action)
        candidate,ungated,_,_,_ = self.practical_reads(obs,action)
        use_practical = obs.severity[:,None] > self.clean_limit
        output = torch.where(use_practical,candidate,low)
        if not compare:
            return output
        anchor = obs.scale*obs.anchor
        control = torch.where(use_practical,ungated,low)
        dose = (output-anchor).norm(dim=-1,keepdim=True)/anchor.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return output,control,anchor,dose


def training_loss(model, obs, clean):
    count = len(clean)
    base = Action(obs.kernel,obs.main,obs.image)
    intact = model.clean_solution(obs,base).unflatten(0,(3,count))
    anchors = (obs.scale*obs.anchor).unflatten(0,(3,count))
    clean_objective = source_loss(intact,clean,anchors)
    practical = Observation(*(x[:2*count] for x in obs))
    action = Action(practical.kernel,practical.main,practical.image)
    candidate,proposal,gain,edit,anchor_power = model.practical_reads(practical,action)
    window = model.real_prior.proposal.window
    with torch.no_grad():
        desired = analysis(clean.repeat(2,1)-anchors[:2].flatten(0,1),window)
        support,weight = shared_support(edit,desired,anchor_power,count)
    mismatch = (gain.unflatten(0,(2,count))-support).square()
    confidence_loss = (mismatch*weight).sum()/(2.*weight.sum().clamp_min(1e-8))
    restoration = waveform_risk(candidate.unflatten(0,(2,count)),clean,window)
    generation = waveform_risk(proposal.unflatten(0,(2,count)),clean,window)
    return clean_objective,restoration+PROPOSAL_WEIGHT*generation+SUPPORT_WEIGHT*confidence_loss


def practical_probe(model):
    prior = model.real_prior
    return prior.proposal.network[-1].weight,prior.confidence[-1].weight
