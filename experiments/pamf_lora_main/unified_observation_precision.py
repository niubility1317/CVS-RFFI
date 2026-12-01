"""Train positive real frequency gains in the native dual-branch MAP likelihood."""

import argparse
import copy
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_guarded_map as guarded
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import band_power, spectrum, transport
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


RUN = f'20261201-phase1-unified-observation-precision-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_observation_precision'
PANEL = base.ScreenPanel(RUN, 'unified_observation_precision', 2026120361, 'rtl_5', 200,
    exclude_wisig_runs=(wave.previous.RUN, wave.RUN, guarded.RUN), wisig_rx='8-8',
    wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'unit_precision_map'))
LOG_BOUND = math.log(2)
LIKELIHOOD_WEIGHT = .10


def log_precision(head, bands, width):
    shape = head(bands).tanh()
    shape = .5*LOG_BOUND*(shape-shape.mean(-1, keepdim=True))
    return F.interpolate(shape, size=width, mode='linear', align_corners=False)


def spectral_precision_delta(value, delta_gain):
    return torch.fft.ifft(delta_gain*spectrum(value, delta_gain.shape[-1]), norm='ortho').flatten(-2)


def relative_likelihood(residual, precision):
    energy = spectrum(residual, precision.shape[-1]).abs().square()
    shape = energy/energy.mean((-2, -1), keepdim=True).clamp_min(1e-8)
    return (precision.exp()*shape-precision).mean()


class ObservationPrecisionUpdate(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = nn.Sequential(
            nn.Conv1d(6, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, frozen_tail, anchor, observed, scale, coarse, original, phase, local_reference,
                bands, variance, action, *, include_diagnostic=False, source_clean=None):
        width = min(1024, observed.shape[-1])
        observed_power = packet_scale(observed).square()
        mismatch = tuple(band_power(spectrum(observed-action(estimate), width), observed_power)
                         for estimate in (coarse, local_reference))
        precision = log_precision(self.gain, torch.cat((bands, torch.stack(mismatch, 1)), 1), width)
        delta_gain = torch.expm1(precision)

        def apply_delta(value):
            return spectral_precision_delta(value, delta_gain)

        first = wave.r17.prior(self.prior, observed, coarse, coarse, variance, action)

        def finish(precision_delta):
            current = weighted_map(action, observed, first, variance, steps=2, initial=coarse,
                                   precision_delta=precision_delta)
            for prior in frozen_tail:
                proposal = wave.r17.prior(prior, observed, coarse, current, variance, action)
                current = weighted_map(action, observed, proposal, variance, steps=2, initial=current,
                                       precision_delta=precision_delta)
            return transport(anchor, phase*(current-original), scale)

        final = finish(apply_delta)
        if source_clean is not None:
            error = observed-action(source_clean/scale)
            return final, LIKELIHOOD_WEIGHT*relative_likelihood(error, precision)
        if include_diagnostic:
            return finish(None), final
        return final


def fixed_proof(dataset):
    return dict(wave.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL.seed,
                architecture='UnifiedCorrectiveMAP with ObservationPrecisionUpdate',
                initialization='official two native branches; fresh copied first R17 prior and unit observation precision',
                likelihood_stages=3, log_precision_bound=LOG_BOUND, source_likelihood_weight=LIKELIHOOD_WEIGHT,
                source_likelihood='paired U clean residual shape at the frozen nominal action; no exact simulation parameters')


def bind(rt, dataset):
    project = Path(rt['project'])
    packets, ids = wave.source_data(rt, dataset)
    reader = wave.source_teacher(rt, dataset)
    model = wave.UnifiedCorrectiveMAP(wave.frozen_parent(project, dataset), wave.source_anchor(project, dataset),
                                     update_factory=ObservationPrecisionUpdate).to(DEVICE)
    wave.parity_smoke(model, as_complex(packets[np.asarray(ids[:2])]), dataset)
    return packets, ids, reader, model.prepare, model, model.recover


def source_forward(model, clean, *encoded):
    return model.update(model.inherited.physical.priors[1:], *encoded, source_clean=clean)


def predict(rt, dataset):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        wave.check_fields(read(root/'source'/other/'fit.json'), fixed_proof(other),
                          'Both source-only observation likelihoods must freeze')
    folder = root/'source'/dataset
    weights, proof = guarded.saved_state(folder, 'gain', 'fit.json', fixed_proof(dataset))
    packets, ids, reader, _, model, _ = bind(rt, dataset)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    paired = dataset=='wisig'

    def restore(raw, *, diagnostic=True):
        out = model(pair(raw) if paired else raw, include_diagnostic=diagnostic)
        values = out if diagnostic else (out,)
        return tuple(complex_iq(value) for value in values) if paired else values

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq: restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, sample, proof['params'], lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered observation-precision worker')
    numerical_policy()
    if phase=='fit':
        wave.dualview.fit(rt, dataset, binder=bind, encoder=wave.encode, proof_factory=fixed_proof,
                          pair_policy=wave.correctable.pair_policy, source_forward=source_forward)
    else:
        predict(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, *PANEL.exclude_wisig_runs)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(base.ROWS))
    row.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
