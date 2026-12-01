"""Truth-blind full predictions for separately trained phase-preserving fusions."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_multiview_formal as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.dura_real_gain_phase_scratch import phase_models
from experiments.pamf_lora_main.dura_real_gain_phase_scratch_source import RUNS as TRAIN, SEEDS
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUNS = {'lora': '20261130-phase1-lora-phase-formal-s2026115017-r01',
        'wisig': '20261130-phase1-wisig-phase-formal-s2026115025-r01'}
RULE = 'positive real 0.75-1.25 gain preserving fresh anchor phase'


def validate_phase_proof(proof, dataset):
    if dataset not in RUNS:
        raise ValueError('Unknown dataset')
    expected = dict(status='SOURCE_FROZEN', dataset=dataset, seed=SEEDS[dataset],
                    updates=18000, phase_steps=6000, V_reads=0, target_reads=0,
                    joint_branch_teacher_weight=.5, fusion_rule=RULE)
    if dataset == 'lora':
        expected.update(U_truth_reads=0, exact_action_reads=0, F_frozen=True)
    else:
        expected.update(F_reads=0, TX_reads=0, pseudo_labels=0, source_views=list(base.SOURCE_SCENES),
                        teacher_policy='source_preselected_r17')
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the fixed phase-preserving source checkpoint')


def load_checkpoint(project, dataset):
    root = Path(project)/'runs'/TRAIN[dataset]
    checkpoint = torch.load(root/'model.pt', map_location=DEVICE, weights_only=True)
    proof = read(root/'fit.json')
    validate_phase_proof(proof, dataset)
    if checkpoint['proof'] != proof:
        raise ValueError('Expected the fixed phase-preserving source checkpoint')
    return checkpoint['model']


def wait_for_source(rt, root):
    state_path = Path(rt['project'])/'runs'/TRAIN[rt['dataset']]/'state.json'
    while True:
        state = read(state_path)
        if state['status'] == 'SOURCE_FROZEN':
            return
        if state['status'] != 'FIT':
            raise RuntimeError(f"Source training did not freeze: {state['status']}")
        try:
            os.kill(state['pid'], 0)
        except ProcessLookupError as error:
            raise RuntimeError('Source worker disappeared before freeze') from error
        write(root/'state.json', dict(status='WAIT_SOURCE', source_run=TRAIN[rt['dataset']],
                                     source_pid=state['pid']), exclusive=False)
        time.sleep(30)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected phase formal run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        wait_for_source(rt, root)
        candidates = (3, 1, 2, 4) if dataset == 'lora' else (7, 6, 0, 5)
        while True:
            available = set(free_gpus())
            gpus = [gpu for gpu in candidates if gpu in available]
            if gpus:
                gpus = gpus[:base.base.WISIG_WORKERS] if dataset == 'wisig' else gpus[:3]
                break
            write(root/'state.json', dict(status='WAIT_GPU', candidates=list(candidates)), exclusive=False)
            time.sleep(30)
        if dataset == 'lora':
            (root/'predictions').mkdir()
        workers = []
        for shard, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            command = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime), str(shard), str(len(gpus))]
            with (root/f'predict-{shard}.log').open('x', encoding='utf-8') as log:
                workers.append(subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
        write(root/'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=gpus), exclusive=False)
        codes = [p.wait() for p in workers]
        if any(codes):
            raise RuntimeError(f'Formal worker failure {codes}; retain partial artifacts')
        if dataset == 'lora':
            from experiments.pamf_lora_main.data import TARGET
            receipts = [read(root/f'shard-{i}-frozen.json') for i in range(len(gpus))]
            if sorted(rx for receipt in receipts for rx in receipt['receivers']) != sorted(TARGET):
                raise ValueError('Missing or duplicate registered receiver')
            write(root/'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
                  views=list(base.base.VIEWS), per_receiver=2000, mode='fusion', target_truth_read=False, shards=receipts))
        elif len(gpus) > 1:
            base.base.freeze_wisig_predictions(root, len(gpus))
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpus=gpus), exclusive=False)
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
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    external = ([runs/TRAIN[dataset], runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', target]
                if dataset == 'lora' else
                [runs/TRAIN[dataset], runs/WISIG_PARENT,
                 runs/'20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference',
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(target), external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


def predict(rt, shard, shards):
    with phase_models():
        if rt['dataset'] == 'lora':
            base.base.predict_lora(rt, shard, shards, checkpoint_loader=load_checkpoint,
                                   channel_context=base.lora_channel_context())
        elif rt['dataset'] == 'wisig':
            base.base.predict_wisig(rt, checkpoint_loader=load_checkpoint, load_legacy_runtime=False,
                                   shard=shard, shards=shards)
        else:
            raise ValueError('Unexpected dataset or WiSig shard')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    pred = commands.add_parser('predict')
    pred.add_argument('runtime', type=Path)
    pred.add_argument('shard', type=int)
    pred.add_argument('shards', type=int)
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
        predict(read(args['runtime']), args['shard'], args['shards'])
