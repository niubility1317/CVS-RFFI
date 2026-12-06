"""Formal predictions for the two independently frozen distilled weights."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_train as candidate
from experiments.pamf_lora_main import shared_scratch_formal as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

RUN = '20261129-phase1-shared-distill-relaxed-formal-s2026112979-r01'
WISIG_RUN = '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02'


def checkpoint_folder(project, dataset):
    if dataset not in ('lora', 'wisig'):
        raise ValueError('Expected registered dataset')
    return project / 'runs' / (candidate.RUN if dataset == 'lora' else WISIG_RUN) / dataset


def load_candidate(project, dataset):
    folder = checkpoint_folder(project, dataset)
    proof = read(folder / 'fit.json')
    checkpoint = torch.load(folder / 'model.pt', map_location=DEVICE, weights_only=True)
    if (checkpoint['proof'] != proof or proof['status'] != 'SOURCE_FROZEN' or
            (proof['dataset'], proof['seed'], proof['steps']) != (dataset, candidate.SEED, candidate.STEPS) or
            proof['initialization'] != 'random_restorer_no_restoration_checkpoint' or
            any(proof[key] for key in ('TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected fixed source-only distilled checkpoint')
    model = ScratchRelaxedDuraRealGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


@contextmanager
def scope():
    original = (base.RUN, base.__spec__, base.load_candidate,
                base.source_run.RUN, base.source_run.SEED, base.source_run.STEPS)
    try:
        base.RUN, base.__spec__, base.load_candidate = RUN, __spec__, load_candidate
        base.source_run.RUN, base.source_run.SEED, base.source_run.STEPS = candidate.RUN, candidate.SEED, candidate.STEPS
        yield
    finally:
        (base.RUN, base.__spec__, base.load_candidate,
         base.source_run.RUN, base.source_run.SEED, base.source_run.STEPS) = original


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    try:
        while True:
            lora = checkpoint_folder(project, 'lora')
            replacement = read(project / 'runs' / WISIG_RUN / 'state.json')
            main = read(project / 'runs' / candidate.RUN / 'state.json')
            if replacement['status'] == 'FAILED' or (main['status'] == 'FAILED' and not (lora/'fit.json').is_file()):
                raise RuntimeError('A source training row failed without a frozen checkpoint')
            if (lora/'fit.json').is_file() and replacement['status'] == 'SOURCE_FROZEN':
                break
            write(root/'state.json', dict(status='WAIT_SOURCE_FROZEN', target_truth_read=False), exclusive=False)
            time.sleep(30)
        while True:
            gpus = [gpu for gpu in free_gpus() if gpu in rt['allowed_gpus']]
            if len(gpus) >= 2:
                break
            write(root/'state.json', dict(status='WAIT_REGISTERED_GPUS', target_truth_read=False), exclusive=False)
            time.sleep(30)
        jobs = {}
        for dataset, gpu in zip(('lora', 'wisig'), gpus[:2], strict=True):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            with (root/f'{dataset}-worker.log').open('x', encoding='utf-8') as log:
                jobs[dataset] = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime), dataset],
                                                 env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        failures = {}
        while jobs:
            for dataset, job in list(jobs.items()):
                code = job.poll()
                if code is not None:
                    if code:
                        failures[dataset] = code
                    del jobs[dataset]
            write(root/'state.json', dict(status='CANDIDATE_PREDICTING', workers={k: v.pid for k, v in jobs.items()},
                                         target_truth_read=False), exclusive=False)
            if jobs:
                time.sleep(10)
        if failures:
            raise RuntimeError(f'Distilled prediction failed: {failures}')
        baseline = project/'runs'/base.BASELINE
        if read(baseline/'state.json')['status'] != 'ALL_FORMAL_PREDICTIONS_FROZEN':
            raise RuntimeError('Matched controls have not been frozen')
        base.assemble(root, project)
        write(root/'state.json', dict(status='ALL_FORMAL_PREDICTIONS_FROZEN', target_truth_read=False,
              datasets=['lora', 'wisig'], views=list(base.formal.VIEWS), controls_from=base.BASELINE), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_truth_read=False), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN), allowed_gpus=[3, 7], cpu_workers=4,
              external_releases=[str(runs/candidate.RUN), str(runs/WISIG_RUN), str(runs/base.BASELINE),
                                 str(releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'),
                                 str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        child = actions.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    with scope():
        {'dispatch': dispatch, 'worker': base.worker, 'publish': publish}[action](**args)
