"""Native LoRa source paths for paired-physical restoration experiments."""

from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE


def aperture_frontend(rt):
    """Load the same deterministic W24 input operator and lawful generic simulator."""
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    archive = Path(rt['project'])/'releases'/f'{TRAIN_RUN}-release'/'experiments'
    package = ModuleType('lora_aperture_archive')
    package.__path__ = [str(archive/'pamf_lora_main')]
    sys.modules[package.__name__] = package
    paths = import_module('experiments').__path__
    paths.insert(0, str(archive))
    try:
        tracker_module = import_module(f'{package.__name__}.dura_w24_model')
    finally:
        paths.pop(0)
    tracker = tracker_module.WideTracker().to(DEVICE).eval().requires_grad_(False)
    return tracker, tracker_module.condition_waveforms


def aperture_transform(rt, joint):
    """Use the archived differentiable W24 input operator without loading a reader."""
    tracker, _ = aperture_frontend(rt)

    def project(wave):
        iq, _ = joint.normalize_aperture(tracker.aperture(wave))
        return torch.complex(iq[:, :, 0], iq[:, :, 1]).flatten(1)

    return project


def lora_classifier(joint, reader, tracker=None):
    @torch.no_grad()
    def classify(wave):
        if tracker is None:
            iq = np.asarray(wave.resolve_conj().contiguous().view(torch.float32).tolist(),
                            dtype=np.float32).view(np.complex64)
            aperture = joint.received_aperture(iq, DEVICE)
        else:
            aperture, _ = joint.normalize_aperture(tracker.aperture(wave))
        return np.asarray(joint.classify_aperture(reader, aperture), dtype=np.int16)

    return classify


def lora_paths(rt, *, load_reader=False, tensor_frontend=False):
    """Load the registered source-U, frozen real-gain anchor, and native R17.

    The physical module takes complete complex 8192-point packets and keeps
    native per-packet normalization inside its own forward. Its coarse stage
    stays frozen; the action estimator and all three priors are trainable.
    The default head is loaded only when explicitly requested for evaluation.
    """
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

    joint, native, old, contract, reader, tracker, prior, physical = boot(rt, load_reader=load_reader)
    source = joint.source_role(Path(old['source_root']), contract, 'U_s')[0]
    prior.model.eval().requires_grad_(False)
    physical.eval().requires_grad_(False)
    physical.estimator.requires_grad_(True)
    physical.priors.requires_grad_(True)

    @torch.no_grad()
    def anchor(received):
        return prior.model(received)

    classifier = lora_classifier(joint,reader,tracker if tensor_frontend else None) if load_reader else None
    return joint, native, source, np.arange(len(source)), anchor, physical, classifier
