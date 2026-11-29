"""B1 timing of fresh phase-preserving fusion after formal prediction freeze."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_scratch_b1 as bench_base
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUNS = {'lora': '20261130-phase1-lora-phase-b1-s2026115033-r01',
        'wisig': '20261130-phase1-wisig-phase-b1-s2026115041-r01'}


def dispatch(runtime):
    from experiments.pamf_lora_main.dura_real_gain_phase_scratch_formal import RUNS as FORMAL, wait_for_source
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected phase benchmark run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        wait_for_source(rt, root)
        formal_state = Path(rt['project'])/'runs'/FORMAL[dataset]/'state.json'
        while True:
            state = read(formal_state)
            if state['status'] == 'PREDICTIONS_FROZEN':
                break
            if state['status'] not in ('WAIT_SOURCE', 'WAIT_GPU', 'PREDICT'):
                raise RuntimeError(f"Formal prediction ended unexpectedly: {state['status']}")
            write(root/'state.json', dict(status='WAIT_FORMAL', formal_run=FORMAL[dataset]), exclusive=False)
            time.sleep(30)
        candidates = (3, 1, 2, 4) if dataset == 'lora' else (7, 6, 0, 3, 5)
        while True:
            available = set(free_gpus())
            selected = [gpu for gpu in candidates if gpu in available]
            if selected:
                gpu = selected[0]
                break
            write(root/'state.json', dict(status='WAIT_GPU', candidates=list(candidates)), exclusive=False)
            time.sleep(30)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'bench.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'bench', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root/'state.json', dict(status='BENCH', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('B1 measurement failed; preserve artifacts')
        write(root/'state.json', dict(status='BENCHMARKED', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, WISIG_PARENT
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RUN, R69_RELEASE
    from experiments.pamf_lora_main.dura_real_gain_phase_scratch_formal import RUNS as FORMAL, TRAIN
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project, run = PurePosixPath(rt['project']), RUNS[dataset]
    runs, releases = project/'runs', project/'releases'
    external = ([runs/TRAIN[dataset], runs/FORMAL[dataset], runs/LORA_ACTION, runs/LORA_GAIN,
                 releases/f'{LORA_GAIN}-release'] if dataset == 'lora' else
                [runs/TRAIN[dataset], runs/FORMAL[dataset], runs/R69_RUN, runs/WISIG_PARENT, releases/R69_RELEASE,
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'bench'):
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
        rt = read(args['runtime'])
        if rt['dataset'] == 'wisig':
            # The historical baseline runtime must register its own imports first.
            # It is used only for this B1 comparison after candidate predictions freeze.
            from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
            load_dura(Path(rt['project']))
        from experiments.pamf_lora_main.dura_real_gain_phase_scratch import phase_models
        from experiments.pamf_lora_main.dura_real_gain_phase_scratch_formal import load_checkpoint
        with phase_models():
            bench_base.bench(rt, runs=RUNS, checkpoint_loader=load_checkpoint)
