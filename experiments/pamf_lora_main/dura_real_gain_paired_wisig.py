"""Frozen R38 and trainable R17 recovery in native WiSig IQ coordinates."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_iq_joint_compact.runtime import load_checkpoint as load_r38
from experiments.pamf_lora_main.dura_real_gain_crossfit_wisig import (
    WISIG_BACKBONE_RELEASE, WISIG_R38, WISIG_R38_ARM,
)
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, WISIG_CACHE, WISIG_PARENT, activate_wisig_archive,
)
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map
from experiments.pamf_unrolled_restore.runtime import load_checkpoint as load_r17


R38_CHECKPOINT = Path(WISIG_R38, WISIG_R38_ARM, 'native_map_prior', 'final.pt')
R17_CHECKPOINT = Path(WISIG_PARENT, 'unroll_unshared', 'native_map_prior', 'final.pt')


def source_paths(project):
    runs = project / 'runs'
    return [runs / R38_CHECKPOINT, runs / R17_CHECKPOINT, runs / WISIG_CACHE / 'cache',
            project / 'releases' / WISIG_BACKBONE_RELEASE]


class WiSigPhysical(nn.Module):
    """R17 with the original coarse output and gradients through action and priors."""

    def __init__(self, model, *, train_coarse=False):
        super().__init__()
        self.r17 = model.requires_grad_(False).eval()
        self.train_coarse = train_coarse
        self.r17.frozen.coarse.requires_grad_(train_coarse)
        self.r17.frozen.estimator.requires_grad_(True)
        self.r17.prior.requires_grad_(True)

    def solve(self, observed):
        if observed.ndim != 2 or observed.shape[-1] != 256 or not observed.is_complex():
            raise ValueError('WiSig expects one complex 256-sample window per packet')
        received = pair(observed)
        # ActionRestorer.estimate detaches just the coarse network. Original R17
        # also disabled the estimator gradient via an outer no_grad context.
        if self.train_coarse:
            base = self.r17.frozen.coarse(received)
            action, native = self.r17.frozen.estimator(received,base)
        else:
            base, action, native = self.r17.frozen.estimate(received)
        variance = native[:, None].expand(-1, 256)
        logvar = native.log().clamp(-16, 4)[:, None, None].expand(-1, 1, 256) / 8
        current = base
        for prior_core in self.r17.prior:
            initial = complex_iq(current)
            innovation = pair(action.adjoint(observed - action(initial)))
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            inputs = torch.cat((received, base, current, innovation, logvar), dim=1)
            prior = complex_iq(base + SCALE * prior_core(inputs))
            current = pair(weighted_map(action, observed, prior, variance, steps=2, initial=initial))
        return complex_iq(current), action

    def forward(self, observed):
        return self.solve(observed)[0]


def wisig_paths(rt, *, load_reader=False, uncompressed_anchor=False, train_coarse=False):
    numerical_policy()
    activate({'frozen_sources': rt['frozen_sources']})
    project = Path(rt['project'])
    anchor_path, physical_path, cache, archive = source_paths(project)
    activate_wisig_archive(archive)
    original = import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    source, allowed, _ = original.core.source_iq(cache)

    if not uncompressed_anchor:
        anchor_model, proof = load_r38(anchor_path, DEVICE)
        if (proof['arm'], proof['epoch'], proof['updates']) != (WISIG_R38_ARM, 20, 4940):
            raise ValueError('Expected fixed source R38 dense_three_quarter E20/4940')
    r17, proof = load_r17(physical_path, DEVICE)
    if (proof['candidate'], proof['epoch'], proof['updates'], len(r17.prior)) != (
            'unroll_unshared', 20, 4940, 3):
        raise ValueError('Expected source-selected R17 unroll_unshared E20/4940')
    if uncompressed_anchor:
        anchor_model = deepcopy(r17)
    anchor_model.requires_grad_(False).eval()
    physical = WiSigPhysical(r17,train_coarse=train_coarse)
    reader = (original.tri.reader_factory(read(archive / 'runtime.json')).eval().requires_grad_(False)
              if load_reader else None)

    @torch.no_grad()
    def anchor(received):
        return complex_iq(anchor_model(pair(received)))

    @torch.no_grad()
    def classify(wave):
        indices = original.classify(reader, wave).argmax(1)
        return np.asarray(indices.cpu().tolist(), dtype=np.int16)

    return source, allowed, anchor, physical, classify if load_reader else None
