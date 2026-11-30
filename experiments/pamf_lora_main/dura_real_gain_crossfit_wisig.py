"""Source-frozen WiSig paths in the original 256-sample observation coordinates."""

from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_iq_joint_compact.design import RUN as WISIG_R38
from experiments.pamf_iq_joint_compact.runtime import load_checkpoint
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, WISIG_CACHE, WISIG_PACKET, activate_wisig_archive, wisig_real_prior,
)
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain
from experiments.pamf_restoration.models import complex_iq, pair


WISIG_BACKBONE_RELEASE = '20261125-phase1-wisig-native-fir-source-m4-r01-release'
WISIG_GAIN = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
WISIG_R38_ARM = 'dense_three_quarter'


def source_paths(project):
    runs = project/'runs'
    return [runs/WISIG_R38/WISIG_R38_ARM/'native_map_prior/final.pt', runs/WISIG_CACHE/'cache',
            runs/WISIG_PACKET/'wisig', runs/WISIG_GAIN/'wisig_real_gain',
            project/'releases'/WISIG_BACKBONE_RELEASE]


def wisig_paths(rt, *, load_reader=True):
    numerical_policy()
    activate({'frozen_sources': rt['frozen_sources']})
    project = Path(rt['project'])
    archive = project / 'releases' / WISIG_BACKBONE_RELEASE
    activate_wisig_archive(archive)
    original = import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    source, indices, _ = original.core.source_iq(project / 'runs' / WISIG_CACHE / 'cache')

    r38, proof = load_checkpoint(
        project / 'runs' / WISIG_R38 / WISIG_R38_ARM / 'native_map_prior' / 'final.pt', DEVICE)
    if (proof['arm'], proof['epoch'], proof['updates']) != (WISIG_R38_ARM, 20, 4940):
        raise ValueError('Expected R38 dense_three_quarter at the preregistered source E20/4940')
    r38.requires_grad_(False).eval()

    proposal_prior = wisig_real_prior(project)
    gain_root = project / 'runs' / WISIG_GAIN
    if read(gain_root / 'wisig_real_gain' / 'fit.json')['newly_read_F'] != 0:
        raise ValueError('Expected the F-free WiSig real-gain control')
    real_gain = load_gain(gain_root, 'wisig', real=True)
    classifier = (original.tri.reader_factory(read(archive / 'runtime.json')).eval().requires_grad_(False)
                  if load_reader else None)

    @torch.no_grad()
    def classify(wave):
        decisions = original.classify(classifier, wave).argmax(1)
        return np.asarray(decisions.cpu().tolist(), dtype=np.int16)

    @torch.no_grad()
    def recover(received):
        if received.ndim != 2 or received.shape[-1] != 256 or not received.is_complex():
            raise ValueError('WiSig expects one complex 256-sample window per packet')
        anchor, _, action, _ = r38.training_outputs(pair(received))
        norm_received, prior, scale = proposal_prior(received)
        proposal = ((prior + real_gain(norm_received, prior)) * scale).flatten(-2)
        return complex_iq(anchor), proposal, action

    return source, indices, classify if load_reader else None, recover
