"""LoRa native real-gain prior with an optional learned CG preconditioner.

Both recovery paths consume complex native packets already divided by the
current packet RMS and return IQ on that same scale.  A caller handling raw
packets must apply the same scale to the input and restore it on the output.
Only the current packet is used to form the action, variance and preconditioner
features; neither clean IQ nor labels are inputs to the recovery paths.
"""

from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, LORA_ACTION, LORA_GAIN, activate_wisig_archive, lora_models,
)
from experiments.pamf_restoration.models import pair
from experiments.pamf_uncertainty_restore.models import weighted_map


def boot_lora(rt, *, load_reader=False):
    """Load the fixed source LoRa weights, with the default reader optional.

    Return ``joint, native, old, contract, reader, U, indices, anchor,
    reference, modified``.  Training can leave ``load_reader`` false to avoid
    loading or querying the classifier; prediction can request its frozen
    default head.  U is the registered hidden-label source role.
    """
    from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy

    numerical_policy()
    activate(rt)
    project = Path(rt['project'])
    release = project / 'releases' / f'{LORA_GAIN}-release'
    plan = read(release / 'runtime.json')
    if plan['run_id'] != LORA_GAIN:
        raise ValueError('Expected the registered native LoRa real-gain release')
    activate_wisig_archive(release)
    activate_wisig_archive(Path(plan['w24_release_root']))
    source, indices, prior = lora_models(project)

    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main import w24_native_training as native

    old = read(project / 'runs' / LORA_GAIN / 'frequency_inphase_native' / 'fit-inputs.json')
    contract = joint.source_contract(Path(old['source_root']))
    reader = None
    if load_reader:
        reader_contract, reader, _, _ = joint.boot(old, DEVICE)
        if reader_contract != contract:
            raise ValueError('Reader and LoRa source contracts differ')
        reader = reader.eval().requires_grad_(False)
    r17 = native.dura_model(project / 'runs' / LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)

    @torch.no_grad()
    def anchor(received):
        return prior.model(received)

    @torch.no_grad()
    def physics(received):
        if received.ndim != 2 or received.shape[-1] != 8192 or not received.is_complex():
            raise ValueError('Expected complex normalized LoRa packets of length 8192')
        prior_iq = anchor(received)
        _, action, variance = r17.estimate(pair(received))
        variance = variance[:, None].expand_as(received.real)
        return prior_iq, action, variance

    def reference(received):
        prior_iq, action, variance = physics(received)
        return weighted_map(action, received, prior_iq, variance, steps=2, initial=prior_iq)

    def modified(preconditioner, received):
        from experiments.pamf_lora_main.dura_real_gain_pcg import preconditioned_map

        prior_iq, action, variance = physics(received)
        residual = action.adjoint((received - action(prior_iq)) / variance)
        weights = preconditioner(received, prior_iq, residual)
        return preconditioned_map(action, received, prior_iq, variance, weights,
                                  steps=2, initial=prior_iq)

    return joint, native, old, contract, reader, source, np.asarray(indices), anchor, reference, modified
