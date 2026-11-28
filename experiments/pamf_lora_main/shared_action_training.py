"""Differentiable R17 action estimation for the shared source-trained variant."""
import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


def differentiable_wisig_outputs(model, received):
    if received.ndim != 3 or received.shape[1:] != (2, 256):
        raise ValueError('Only current received IQ2x256 required')
    base, action, native = model.frozen.estimate(received)
    variance = native[:, None].expand(-1, 256)
    observed = complex_iq(received)
    current = base
    logvar = native.log().clamp(-16, 4)[:, None, None].expand(-1, 1, 256) / 8
    for k in range(3):
        innovation = pair(action.adjoint(observed - action(complex_iq(current))))
        innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        inputs = torch.cat((received, base, current, innovation, logvar), 1)
        prior = base + SCALE * model.prior[0 if len(model.prior) == 1 else k](inputs)
        current = pair(weighted_map(action, observed, complex_iq(prior), variance,
                                    steps=2, initial=complex_iq(current)))
    return current, variance, action, base
