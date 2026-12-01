"""Fit phase-preserving spectral gain to the original DURA terminal prior update."""

import argparse
import copy
import os
from pathlib import Path

import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_dualview_prior_gain as dualview
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_warm_prior_gain as r17
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.shared_first_prior_realgain import spectrum, transport
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_scratch_train import source_data


SEED = dualview.SEED
PANEL_SEED = 2026120229
RUN = f'20261201-phase1-shared-terminal-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_terminal_prior_gain'
PANEL = base.ScreenPanel(RUN, 'terminal_prior_gain', PANEL_SEED, 'rtl_9', 1000,
    exclude_wisig_runs=(*dualview.PANEL.exclude_wisig_runs, dualview.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('ungained_terminal_prior',))


class TerminalPriorGain(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = inline.spectral_gain_head()

    def forward(self, anchor, observed, scale, coarse, middle, original, phase, features, variance,
                innovation, action, *, include_diagnostic=False):
        learned_prior = r17.prior(self.prior, observed, coarse, middle, variance, action)
        enhanced_prior = learned_prior+inline.gain_edit(self.gain, features, innovation, observed)

        def finish(proposal):
            solved = r17.solve(observed, middle, proposal, variance, action)
            return transport(anchor, phase*(solved-original), scale)

        final = finish(enhanced_prior)
        if include_diagnostic:
            return finish(learned_prior), final
        return final


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, scale, coarse, middle, original_prior, original, real, variance, action = (
        prepare(received, include_terminal_prior=True))
    phase, _, features = inline.anchor_features(anchor, observed, scale, coarse, original, real, variance)
    innovation = spectrum(original_prior-middle, min(1024, observed.shape[-1]))
    return anchor, observed, scale, coarse, middle, original, phase, features, variance, innovation, action


def bind(rt, dataset):
    packets, ids = source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    cores, prepare, _ = r17.load_backbone(Path(rt['project']), dataset)
    model = TerminalPriorGain(cores[-1]).to(DEVICE)
    return packets, ids, reader, prepare, model, model


def fixed_proof(dataset):
    return dict(dualview.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL_SEED,
                initialization='legal terminal R17 prior with fresh unit spectral gain and fixed first two solves',
                spectral_direction='frozen R17 terminal prior minus its preceding physical solution')


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered terminal-prior row and GPU')
    numerical_policy()
    if phase=='fit':
        dualview.fit(rt, dataset, binder=bind, encoder=encode, proof_factory=fixed_proof)
    else:
        inline.predict_on_panel(rt, dataset, PANEL, fixed_proof, binder=bind, encoder=encode)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, PANEL.exclude_wisig_runs,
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
