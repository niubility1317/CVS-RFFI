"""Learn a packetwise correlated likelihood inside the real-gain/R17 MAP solve."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery, energy
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import prior_target_from_residual, proposal_loss
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, zero_output


MAX_LAG = .65
LAG_WEIGHT = .20
ACTION_WEIGHT = .08
VARIANCE_WEIGHT = .02


def whiten(signal, coefficient):
    """Causal first-order innovation on the recorded samples, with a zero prehistory."""
    previous = F.pad(signal[..., :-1], (1, 0))
    return signal - coefficient[:, None] * previous


def precision(signal, coefficient):
    filtered = whiten(signal, coefficient)
    future = F.pad(filtered[..., 1:], (0, 1))
    return (filtered - coefficient.conj()[:, None] * future) / (1. + coefficient.abs().square()[:, None])


class PrecisionAction:
    """Expose physical A and the weighted adjoint A* W consumed by the normal equations."""

    def __init__(self, physical, coefficient):
        self.physical, self.coefficient = physical, coefficient

    def __call__(self, signal):
        return self.physical(signal)

    def adjoint(self, residual):
        return self.physical.adjoint(precision(residual, self.coefficient))


def lag_product(signal):
    return (signal[..., :-1].conj() * signal[..., 1:]).mean(-1)


def normalized_lag(signal):
    previous, following = signal[..., :-1], signal[..., 1:]
    return lag_product(signal) / (energy(previous) * energy(following)).sqrt()


def cap_coefficient(coefficient, maximum):
    return coefficient * (maximum / coefficient.abs().clamp_min(1e-8)).clamp_max(1.)


class ColoredInnovationRecovery(TrustedStageRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.lag_head = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), zero_output(nn.Linear(32, 2)))

    def observation_action(self, observed, coarse, local, action, sigma, trust):
        base = complex_iq(coarse) if self.anchor == 'posterior' else local
        residual = observed - action(base)
        local_residual = observed - action(local) if self.anchor == 'posterior' else observed - complex_iq(coarse)
        lag = torch.stack(tuple(normalized_lag(x) for x in (observed, residual, local_residual)), dim=-1)
        strength = trust[:, 0, 0].clamp(0., 1.)
        auxiliary = torch.stack(((energy(residual) / (2. * sigma)).log(),
                                 (energy(local_residual) / energy(observed)).log(), strength), dim=-1)
        features = torch.cat((lag.real, lag.imag, auxiliary), dim=-1).clamp(-12., 12.)
        coefficient = torch.view_as_complex(self.lag_head(features).tanh())
        coefficient = cap_coefficient(coefficient, 1.) * MAX_LAG * strength
        return PrecisionAction(action, coefficient)

    def solve_stage(self, action, observed, prior, variance, context, extra_prior, *, reuse):
        if not reuse:
            return super().solve_stage(action, observed, prior, variance, context, extra_prior, reuse=False)
        if variance.shape != (len(observed),) or extra_prior is not None:
            raise ValueError('Expected one real R07 variance per native packet')
        innovation = action.adjoint(observed - action(context))
        return reused_map(action, prior, context, variance[:, None], innovation)


def without_colored_innovation(model, observed):
    return model.recover(observed, enable_observation_action=False)[0]


@torch.no_grad()
def source_lag_target(residual, batch):
    coefficient = lag_product(residual) / energy(residual[..., :-1])
    return torch.cat((cap_coefficient(coefficient[:2 * batch], MAX_LAG),
                      torch.zeros_like(coefficient[2 * batch:])))


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, sigma, _, _, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    residual = action(source_clean) - observed
    target_prior = prior_target_from_residual(source_clean, action, residual, sigma)
    target_prior = torch.cat((target_prior[:2 * batch], source_clean[2 * batch:]))
    stage_loss = proposal_loss(proposals, target_prior, source_clean, batch)

    coefficient = action.coefficient
    target_lag = source_lag_target(residual, batch)
    lag_error = ((coefficient - target_lag).abs().square() / MAX_LAG**2).reshape(3, batch)
    first, second, intact = lag_error
    lag_loss = (.25 * (first + second) + .50 * torch.maximum(first, second) + .25 * intact).mean()
    action_loss = (energy(residual) / energy(observed)).mean()
    whitened = .5 * energy(whiten(residual, coefficient)) / (1. + coefficient.abs().square())
    variance_loss = F.smooth_l1_loss(sigma.log(), whitened.detach().clamp(1e-7, 1.).log())
    auxiliary = stage_loss + LAG_WEIGHT * lag_loss + ACTION_WEIGHT * action_loss + VARIANCE_WEIGHT * variance_loss
    wave = restored[0]
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), auxiliary
