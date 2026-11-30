"""Insert real spectral preconditioning into the frozen WiSig R17 solves."""

from importlib import import_module
from pathlib import Path

import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, WISIG_CACHE, WISIG_PARENT, activate_wisig_archive,
)
from experiments.pamf_lora_main.dura_real_gain_pcg import preconditioned_map
from experiments.pamf_restoration.models import complex_iq, pair


def restore_wisig(model, preconditioner, observed):
    """Keep R17's coarse estimate, action, priors, and six CG steps fixed."""
    if observed.ndim != 2 or observed.shape[-1] != 256 or not observed.is_complex():
        raise ValueError('WiSig expects one complex 256-sample window per packet')
    received = pair(observed)
    with torch.no_grad():
        base, action, native = model.frozen.estimate(received)
    variance = native[:, None].expand(-1, 256)
    logvar = native.log().clamp(-16, 4)[:, None, None].expand(-1, 1, 256) / 8
    current = base
    for prior_core in model.prior:
        current_iq = complex_iq(current)
        adjoint_residual = action.adjoint(observed - action(current_iq))
        innovation = pair(adjoint_residual)
        innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        inputs = torch.cat((received, base, current, innovation, logvar), dim=1)
        prior = complex_iq(base + SCALE * prior_core(inputs))
        weights = preconditioner(observed, prior, adjoint_residual)
        current = pair(preconditioned_map(action, observed, prior, variance, weights,
                                          steps=2, initial=current_iq))
    return complex_iq(current)


def boot_wisig(rt):
    """Load the validated source U roles and the exact source-selected R17."""
    from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy

    numerical_policy()
    activate({'frozen_sources': rt['frozen_sources']})
    project = Path(rt['project'])
    archive = project / 'releases' / '20261125-phase1-wisig-native-fir-source-m4-r01-release'
    activate_wisig_archive(archive)
    source_loader = import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    source, indices, _ = source_loader.core.source_iq(project / 'runs' / WISIG_CACHE / 'cache')

    from experiments.pamf_unrolled_restore.runtime import load_checkpoint

    path = project / 'runs' / WISIG_PARENT / 'unroll_unshared' / 'native_map_prior' / 'final.pt'
    model, proof = load_checkpoint(path, DEVICE)
    if (proof['candidate'], proof['epoch'], proof['updates'], len(model.prior)) != (
            'unroll_unshared', 20, 4940, 3):
        raise ValueError('Expected frozen original source-selected R17 E20/4940')
    model.requires_grad_(False).eval()

    def modified_callable(preconditioner, observed):
        return restore_wisig(model, preconditioner, observed)

    return source, indices, model, modified_callable


@torch.no_grad()
def check_wisig_identity(original_model, modified_callable, preconditioner, observed):
    """Check actual R17 against the identity-initialized adapter on source IQ."""
    expected = complex_iq(original_model(pair(observed)))
    actual = modified_callable(preconditioner, observed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
