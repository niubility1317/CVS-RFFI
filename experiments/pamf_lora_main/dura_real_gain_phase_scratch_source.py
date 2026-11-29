"""Source-only retraining entry point for the phase-preserving fusion."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_multiview_source as base
from experiments.pamf_lora_main.dura_real_gain_phase_scratch import phase_models

RUNS = {'lora': '20261130-phase1-lora-phase-scratch-s2026115001-r01',
        'wisig': '20261130-phase1-wisig-phase-scratch-s2026115009-r01'}
SEEDS = {'lora': 2026115001, 'wisig': 2026115009}
GPUS = {'lora': 3, 'wisig': 7}
MIN_FREE_MIB = {'lora': 10240, 'wisig': 4096}


def fit(rt):
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected phase scratch run')
    previous_seeds = base.SEEDS
    try:
        base.SEEDS = SEEDS
        with phase_models():
            model, proof = (base.lora_fit if dataset == 'lora' else base.wisig_fit)(rt)
    finally:
        base.SEEDS = previous_seeds
    torch.cuda.synchronize()
    proof.update(status='SOURCE_FROZEN', parameters=sum(p.numel() for p in model.parameters()),
                 fusion_rule='positive real 0.75-1.25 gain preserving fresh anchor phase',
                 initialization='fresh anchor, physical R02/R07/R17 and phase-preserving gain')
    root = Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected phase scratch run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = GPUS[dataset]
        lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                         '--format=csv,noheader,nounits'], text=True).splitlines()
        free = dict(tuple(int(v.strip()) for v in line.split(',')) for line in lines)
        if free[gpu] < MIN_FREE_MIB[dataset]:
            raise RuntimeError('Registered GPU lacks required free memory')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
            if proc.wait():
                raise RuntimeError('Source training failed; partial artifacts retained')
        write(root/'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, WISIG_PARENT
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project, run = PurePosixPath(rt['project']), RUNS[dataset]
    runs, releases = project/'runs', project/'releases'
    external = ([runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release'] if dataset == 'lora' else
                [runs/WISIG_PARENT, runs/'20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache',
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'fit'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        fit(read(args['runtime']))
