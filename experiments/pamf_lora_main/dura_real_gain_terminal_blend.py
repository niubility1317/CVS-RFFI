"""Blend two source-trained terminal priors before a shared physical solve."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import BANDS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_restoration.models import complex_iq


class TerminalPriorBlend(TrustedStageRecovery):
    def __init__(self, base, alternate_state):
        super().__init__(base.original, base.anchor)
        self.load_state_dict(base.state_dict(), strict=True)
        self.requires_grad_(False)
        self.alternate = deepcopy(self.original.physical.priors[-1]).requires_grad_(False)
        prefix = 'original.physical.priors.2.'
        if len(self.original.physical.priors) != 3 or any(not name.startswith(prefix) for name in alternate_state):
            raise ValueError('Expected the alternate terminal prior of the same three-stage model')
        self.alternate.load_state_dict({name.removeprefix(prefix): value for name, value in alternate_state.items()})
        self.blend = nn.Sequential(nn.Conv1d(5, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                   nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.zeros_(self.blend[-1].bias)

    def terminal_proposal(self, proposal, prior_input, prior_delta, context, adjoint, trust):
        delta = SCALE * complex_iq(self.alternate(prior_input) - prior_delta)
        spectra = torch.fft.fft(torch.stack((delta, context, adjoint), dim=1), norm='ortho')
        stride = context.shape[-1] // BANDS
        power = F.avg_pool1d(spectra.abs().square(), stride)
        relative = (power / power.mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        cross = F.avg_pool1d((spectra[:, :1].conj() * spectra[:, 1:]).real, stride)
        energy = (power[:, :1] * power[:, 1:]).clamp_min(1e-24).sqrt()
        alignment = (cross / energy).clamp(-1., 1.)
        gain = self.blend(torch.cat((relative, alignment), dim=1)).sigmoid()
        gain = F.interpolate(gain, size=context.shape[-1], mode='linear', align_corners=False)
        gain = (gain * trust.clamp(0., 1.).sqrt()).squeeze(1)
        return proposal + torch.fft.ifft(gain * spectra[:, 0], norm='ortho')
