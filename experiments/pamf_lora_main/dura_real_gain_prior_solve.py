"""Inject real spectral scaling inside two-stage DURA prior/CG inference."""

import torch
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_r46_cuda_graph import program as physical


def scaled_prior_dura(model, gain, received, r17):
    if received.ndim != 2 or received.shape != r17.shape or received.shape[-1] != 256 or len(model.prior) != 2:
        raise ValueError('Expected paired 256-point IQ and frozen two-stage DURA')
    received_pair = pair(received)
    with torch.no_grad():
        base = model.frozen.coarse(received_pair)
        action, native = physical.estimate(model.frozen.estimator, received_pair, base)
    variance = native[:, None].expand(-1, 256)
    logvar = native.log().clamp(-16, 4)[:, None, None].expand(-1, 1, 256) / 8
    current = base
    gains = []
    for core in model.prior:
        initial = complex_iq(current)
        innovation = pair(action.adjoint(received-action(initial)))
        innovation = innovation / (innovation.square().mean((1, 2), keepdim=True)+1e-6).sqrt()
        prior = base + SCALE*core(torch.cat((received_pair,base,current,innovation,logvar),1))
        adjusted, weight = gain(received, complex_iq(prior), r17)
        current = pair(physical.weighted_map(action, received, adjusted, variance, initial=initial))
        gains.append(weight)
    return complex_iq(current), gains
