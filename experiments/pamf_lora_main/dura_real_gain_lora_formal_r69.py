"""Freeze the source-trained LoRa R69 adaptation on the registered full matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
from experiments.pamf_lora_main.data import TARGET
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261128-phase1-lora-r69-formal-control-s2026114433-r01'
COUNT, BATCH = 2000, 8


@torch.no_grad()
def predict(rt):
    joint, _, old, contract, reader, _, _, _ = base.boot(rt)
    from experiments.pamf_lora_main.w24_native_full import VIEWS, channel_job
    from experiments.pamf_lora_main.w24_residual_pilot import r69_baseline, restore_r69
    project, root, source = Path(rt['project']), Path(rt['run_root']), Path(old['source_root'])
    r69 = r69_baseline(dict(rt, source_root=str(source)), contract, DEVICE)

    def decisions(raw):
        restored, _ = restore_r69(raw, *r69, DEVICE)
        iq = np.asarray(restored)
        result = joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE))
        return np.asarray(result, dtype=np.int16)

    if decisions(joint.source_role(source, contract, 'U_s')[0][:2]).shape != (2,):
        raise ValueError('Real-checkpoint source U no-query smoke failed')
    target = Path(rt['native_target_root'])
    joint.target_contract(target)
    output = root / 'predictions'
    output.mkdir()
    times = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rx in TARGET:
            raw = joint.native(target, rx, COUNT)
            for scene in VIEWS:
                started = monotonic()
                if scene == 'clean':
                    packets = raw
                else:
                    packets = np.stack(list(pool.map(partial(channel_job, scene, rx), enumerate(raw), chunksize=16)))
                values = np.concatenate([decisions(packets[i:i+BATCH]) for i in range(0, COUNT, BATCH)])
                if values.shape != (COUNT,) or ((values < 0) | (values >= 10)).any():
                    raise ValueError('Invalid frozen default-head predictions')
                np.save(output / f'{rx}__{scene}__adapted_r69.npy', values, allow_pickle=False)
                times[f'{rx}/{scene}'] = monotonic() - started
                print('LORA_R69_FORMAL_VIEW', rx, scene, COUNT, flush=True)
    write(root / 'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
          views=list(VIEWS), per_receiver=COUNT, mode='adapted_r69', target_truth_read=False,
          identity='LoRa source-trained R69 architecture with historical gate and half-dose; not WiSig DURA v1',
          seconds=times, note='Hold for independent truth-side scoring after candidate formal predictions freeze.'))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        available = free_gpus()
        gpu = next(g for g in (3, 7, 2, 1, 6, 4, 0, 5) if g in available)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root / 'predict.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='PREDICT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Formal LoRa R69 prediction failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_residual_pilot import R69_GATE, R69_TRAIN
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN), native_target_root=str(target),
              external_releases=[str(runs / value) for value in (LORA_ACTION, base.LORA_GAIN, R69_TRAIN, R69_GATE)] +
              [str(target)] + [str(releases / f'{value}-release') for value in (base.LORA_GAIN, R69_TRAIN, R69_GATE)])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'predict'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        predict(read(args['runtime']))
