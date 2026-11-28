"""Shared MAP relaxation with packet-length-scaled frequency context."""
import argparse
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_fullfusion_run as base
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch
from experiments.pamf_lora_main.shared_spectralmap_run import SharedSpectralMapGain

RUN = '20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01'
PARENT, SEED, STEPS = base.PARENT, base.SEED, base.STEPS
ANCHOR_REAL, load_trainable_r17 = base.ANCHOR_REAL, base.load_trainable_r17
NATIVE_LORA_GAIN = True


class SharedScaledFrequencyGain(SharedSpectralMapGain):
    """Sample the same normalized frequency intervals for either packet length."""
    def __init__(self, width, *, anchor_real, correction_cap=.05):
        if width not in (32, 1024):
            raise ValueError('Expected registered 256- or 8192-sample packet')
        super().__init__(width, anchor_real=anchor_real, correction_cap=correction_cap)
        dilation = width // 32
        self.relax = torch.nn.Sequential(
            torch.nn.Conv1d(5, 32, 7, padding=3*dilation, dilation=dilation, padding_mode='circular'),
            torch.nn.SiLU(),
            torch.nn.Conv1d(32, 1, 7, padding=3*dilation, dilation=dilation, padding_mode='circular'))
        torch.nn.init.zeros_(self.relax[-1].weight)
        torch.nn.init.constant_(self.relax[-1].bias, -2.)


SharedPhysicalSolveGain = SharedScaledFrequencyGain


def worker(runtime, dataset):
    rt = read(runtime)
    original = base.SharedPhysicalSolveGain
    base.SharedPhysicalSolveGain = SharedScaledFrequencyGain
    try:
        base.fit(rt, dataset, initial_anchor_identity=False,
                 solver_description='normalized_frequency_context_real_relaxed_two_cg_steps',
                 final_correction_capped=False, extra_gradient_layer='relax', native_lora_gain=True)
    finally:
        base.SharedPhysicalSolveGain = original


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              lora_frozen_root=str(runs / PARENT), allowed_gpus=[2, 3],
              external_releases=[str(runs / n) for n in (base.LORA_ACTION, base.LORA_GAIN,
                  base.WISIG_CACHE, base.WISIG_PACKET, base.WISIG_PARENT, PARENT,
                  '20261128-diagnostic-lora-r69-full-w24-s2026112895-r01')]
                  + [str(releases / REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    child = commands.add_parser('dispatch')
    child.add_argument('runtime', type=Path)
    child = commands.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
