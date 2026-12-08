"""Frozen same-domain readouts for task-guided source-only restoration."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_GAIN
from experiments.pamf_lora_main.shared_practical_urban_run import exact_forward_surrogate, source_teacher


def training_reader(rt, side):
    if side == 'wisig':
        return source_teacher(rt, side)

    # Activate the registered LoRa archive through fit_pools before importing
    # this reader. Only its own classifier weights and stateless tracker are used.
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main.w24_packet_reconstruction import source_tools

    source = Path(rt['project'])/'runs'/LORA_GAIN/'frequency_inphase_native'
    original = read(source/'fit-inputs.json')
    joint.activate(original)
    contract = joint.source_contract(Path(original['source_root']))
    reader = joint.load_classifier(original, contract, DEVICE)
    tracker, _ = source_tools(original, DEVICE)
    tracker.requires_grad_(False)

    def classify(wave):
        incoming = wave.detach().contiguous().view(torch.float32).cpu()
        raw = np.from_dlpack(incoming).view(np.complex64)
        exact = joint.received_aperture(raw, DEVICE)
        if wave.requires_grad:
            surrogate, _ = joint.normalize_aperture(tracker.aperture(wave))
            exact = exact_forward_surrogate(exact, surrogate)
        return reader(exact)[0]

    return classify


def distribution_error(logits, target):
    return F.kl_div(logits.log_softmax(-1), target, reduction='none').sum(-1)


def fingerprint_loss(reader, result, targets, batch):
    """Match the clean decision on both observed views and protect the clean readout."""
    n_view = batch * 2
    waves = torch.cat((result.restored, result.coarse[:n_view]))
    output, coarse = reader(waves).split((len(result.restored), n_view))
    paired_target = targets.repeat(2, 1)
    identity = distribution_error(output[:n_view], paired_target).reshape(2, batch)
    protect = distribution_error(output[n_view:], targets[::4])
    anchor_error = distribution_error(coarse, paired_target)
    return .65 * identity.mean() + .35 * identity.amax(0).mean() + .25 * anchor_error.mean() + protect.mean()
