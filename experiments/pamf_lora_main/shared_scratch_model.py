"""Length-independent source-trained DURA and real-frequency-gain restorer."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_reception_restore.models import ComplexTFUNet, Core
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


class PacketActionEstimator(nn.Module):
    """DURA's packet-level action estimator for both registered lengths."""

    def __init__(self, widths=(32, 64, 96, 128)):
        super().__init__()
        self.core = Core(incoming=4, outgoing=4, widths=widths)
        self.global_head = nn.Linear(widths[-1], 129)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)
        impulse = torch.zeros(64)
        impulse[0] = 1.
        self.register_buffer('initial_kernel', impulse)

    def forward(self, received, coarse, *, variance_from_minimum=None, action_factory=Action):
        if received.ndim != 3 or received.shape[1] != 2 or received.shape != coarse.shape:
            raise ValueError('Expected matching two-channel received and coarse packets')
        features = self.core.encoder(torch.cat((received, coarse), 1))
        value = features[-1]
        global_value = self.global_head(value.mean(-1))
        kernel = torch.complex(global_value[:, :64] + self.initial_kernel, global_value[:, 64:128])
        kernel = kernel / kernel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        for module, skip in zip(self.core.decode, features[-2::-1], strict=True):
            value = module(torch.cat((F.interpolate(value, size=skip.shape[-1], mode='linear',
                                                     align_corners=False), skip), 1))
        point = self.core.out(value)
        main = 1 + torch.complex(point[:, 0], point[:, 1])
        image = torch.complex(point[:, 2], point[:, 3])
        fraction = torch.sigmoid(global_value[:, -1] + .351)
        lower = math.log(1e-8)
        log_variance = lower * (1 - fraction)
        if variance_from_minimum is not None:
            # Preserve the evaluation order used by the inherited numerical calibration.
            log_variance = torch.where(variance_from_minimum, lower + (-lower) * fraction, log_variance)
        return action_factory(kernel, main, image), log_variance.exp()


class ScratchDuraRealGain(nn.Module):
    """DURA coarse/action/unroll plus phase-aligned real gain on each FFT bin."""

    def __init__(self):
        super().__init__()
        self.coarse = ComplexTFUNet()
        self.estimator = PacketActionEstimator()
        prior = Core(incoming=9)
        self.priors = nn.ModuleList([prior, copy.deepcopy(prior), copy.deepcopy(prior)])
        self.gain = nn.Sequential(nn.Conv1d(3, 32, 7, padding=3, padding_mode='circular'),
                                  nn.SiLU(), nn.Conv1d(32, 1, 7, padding=3, padding_mode='circular'))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, received, *, return_context=False):
        if received.ndim != 2 or received.shape[-1] not in (256, 8192) or not received.is_complex():
            raise ValueError('Expected a complex 256- or 8192-sample packet')
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        observed = received / scale
        incoming = pair(observed)
        coarse = self.coarse(incoming)
        action, variance = self.estimator(incoming, coarse)
        current = coarse
        n = received.shape[-1]
        logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, n)
        for prior in self.priors:
            innovation = pair(action.adjoint(observed - action(complex_iq(current))))
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            proposal = coarse + SCALE * prior(torch.cat((incoming, coarse, current, innovation, logvar), 1))
            current = pair(weighted_map(action, observed, complex_iq(proposal), variance[:, None].expand_as(observed.real),
                                        steps=2, initial=complex_iq(current)))
        estimate = complex_iq(current)
        phase = action.main / action.main.abs().clamp_min(1e-6)
        aligned = estimate * phase.conj()
        reference = observed * phase.conj()
        a, b = (torch.fft.fft(z, norm='ortho') for z in (aligned, reference))
        power = b.abs().square().mean(-1, keepdim=True).clamp_min(1e-6)
        features = torch.stack((a.abs().square()/power, b.abs().square()/power,
                                (a-b).abs().square()/power), 1).log1p()
        real_gain = torch.exp(math.log(2.) * self.gain(features).squeeze(1).tanh())
        restored = scale * phase * torch.fft.ifft(real_gain * a, norm='ortho')
        if return_context:
            return restored, observed, scale, action, variance
        return restored
