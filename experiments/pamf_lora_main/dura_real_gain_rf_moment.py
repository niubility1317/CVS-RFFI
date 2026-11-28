"""Differentiable packet-level amplitude and phase summaries from source IQ."""

import torch


def _moments(z):
    power=z.abs().square()
    mean_power=power.mean(-1)
    scale=1.+mean_power
    cubic=(z*power).mean(-1)/scale.pow(1.5)
    lag=(z[:,1:]*z[:,:-1].conj()).mean(-1)/scale
    fourth=power.square().mean(-1)/scale.square()
    return torch.stack((mean_power.log1p(),fourth,cubic.real,cubic.imag,lag.real,lag.imag),dim=-1)


def rf_moment_loss(output, clean):
    return (_moments(output)-_moments(clean)).square().mean()
