"""Source-teacher training of a shared packet-conditioned MAP relaxation."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_fullfusion_run as base
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch, score
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_uncertainty_restore.models import weighted_map

RUN = '20261128-phase1-shared-relaxedmap-gain-s2026112957-r01'
PARENT, SEED, STEPS = base.PARENT, base.SEED, base.STEPS
ANCHOR_REAL, load_trainable_r17 = base.ANCHOR_REAL, base.load_trainable_r17


class SharedRelaxedMapGain(SharedPhaseTrackGain):
    """Learn a bounded per-packet relaxation of a physical MAP correction."""
    def __init__(self, width, *, anchor_real, correction_cap=.05):
        super().__init__(width, anchor_real=anchor_real, correction_cap=correction_cap)
        self.relax = torch.nn.Sequential(torch.nn.Linear(3, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
        torch.nn.init.zeros_(self.relax[-1].weight)
        torch.nn.init.constant_(self.relax[-1].bias, -2.)

    def forward(self, received, real_gain, r17, action):
        prior = super().forward(received, real_gain, r17, action)
        mapped = weighted_map(action, received, prior, action.variance, steps=2, initial=prior)
        power = received.abs().square().mean(-1).clamp_min(1e-12)
        residual = (received-action(prior)).abs().square().mean(-1) / power
        correction = (mapped-prior).abs().square().mean(-1) / power
        variance = action.variance.reshape(len(received), -1).mean(-1) / power
        features = torch.stack((residual, correction, variance), -1).clamp_min(0).log1p()
        weight = self.relax(features).sigmoid()
        return prior + weight * (mapped-prior)


SharedPhysicalSolveGain = SharedRelaxedMapGain


def worker(runtime, dataset):
    rt = read(runtime)
    original = base.SharedPhysicalSolveGain
    base.SharedPhysicalSolveGain = SharedRelaxedMapGain
    try:
        base.fit(rt, dataset, initial_anchor_identity=False,
                 solver_description='packet_conditioned_relaxed_two_cg_steps', final_correction_capped=False,
                 extra_gradient_layer='relax')
        base.predict(rt, dataset)
    finally:
        base.SharedPhysicalSolveGain = original
    result = subprocess.run([sys.executable, '-u', '-m', __spec__.name, 'score', str(runtime), dataset],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise RuntimeError('Independent source scoring failed')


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
    for phase in ('dispatch', 'worker', 'score'):
        child = commands.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase != 'dispatch':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name)
    elif action == 'score':
        score(read(args['runtime']), args['dataset'])
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
