"""Freeze the preregistered full WiSig phase-preserving candidate."""

import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_CACHE, WISIG_PACKET, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.dura_real_gain_phase_rank import PhaseRankGain
from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import setup
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_restoration.models import pair, complex_iq

RUN = '20261129-phase1-wisig-phasegain-formal-s2026114665-r01'
TRAIN = '20261128-phase1-wisig-phase-rank-s2026114633-r01'
VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
COUNT, BATCH = 168000, 128


@torch.no_grad()
def predict(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    pipeline = load_dura(project)
    source, source_ids, r17, _, _ = setup(rt)
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project / 'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    trained = project / 'runs' / TRAIN
    checkpoint = torch.load(trained / 'gain.pt', map_location='cuda:0', weights_only=True)
    proof = read(trained / 'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114633, 2000) or any(proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected fixed lawful source-only phase-gain checkpoint')
    gain = PhaseRankGain().to('cuda:0').eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['weights'], strict=True)

    def decisions(batch):
        y = as_complex(batch)
        restored, = pipeline(pair(y))
        anchor = complex_iq(restored.clone())
        wave, _ = gain(y, anchor, r17(y)[0])
        return np.asarray(original.classify(reader, wave).argmax(1).cpu().tolist(), dtype=np.int16)

    if decisions(source[source_ids[:2]]).shape != (2,):
        raise ValueError('Frozen real checkpoints must pass source U no-query smoke')
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
            'FORMAL_REFERENCE_READY', COUNT, list(VIEWS), True):
        raise ValueError('Original registered seven-view reference required')
    ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    if ids.shape != (COUNT,) or len(np.unique(ids)) != COUNT:
        raise ValueError('Original unique physical population required')
    np.save(root / 'physical_ids.npy', ids, allow_pickle=False)
    timings = {}
    for view in VIEWS:
        received = np.load(reference / (view + '.npy'), mmap_mode='r', allow_pickle=False)
        if received.shape != (COUNT, 2, 256):
            raise ValueError('Registered received observation shape differs')
        output = np.lib.format.open_memmap(root / f'{view}.prediction.npy', mode='w+', dtype=np.int16, shape=(COUNT,))
        started = monotonic()
        for begin in range(0, COUNT, BATCH):
            end = min(begin + BATCH, COUNT)
            value = decisions(received[begin:end])
            if value.shape != (end - begin,) or ((value < 0) | (value >= 6)).any():
                raise ValueError('Invalid fixed-head classification')
            output[begin:end] = value
            if end % 8192 == 0:
                print('WISIG_PHASEGAIN_FORMAL_PROGRESS', view, end, flush=True)
        output.flush()
        torch.cuda.synchronize()
        timings[view] = monotonic() - started
        print('WISIG_PHASEGAIN_FORMAL_VIEW', view, COUNT, flush=True)
    write(root / 'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', count=COUNT, views=list(VIEWS),
          modes=['phase_gain'], TX_truth_reads=0, target_fitting=False, runtime_batch=BATCH, seconds=timings,
          note='Hold for independent truth-side scoring after all preregistered candidate predictions freeze.'))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        available = free_gpus()
        gpu = next(g for g in (3, 2, 1, 6, 4, 7, 0, 5) if g in available)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root / 'predict.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='PREDICT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Formal control prediction failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              external_releases=[str(runs / value) for value in (TRAIN, PARENT, WISIG_CACHE, WISIG_PARENT, WISIG_PACKET, R69_RUN)] +
              [str(runs / '20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'),
               str(releases / '20261125-phase1-wisig-native-fir-source-m4-r01-release'), str(releases / R69_RELEASE)])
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
