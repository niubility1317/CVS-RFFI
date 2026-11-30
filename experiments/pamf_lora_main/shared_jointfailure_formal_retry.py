"""Resume failed LoRa formal prediction without disturbing live WiSig worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE
from experiments.pamf_lora_main import shared_jointfailure_formal as core
from experiments.pamf_lora_main import shared_jointfailure_target as pilot

RUN = '20261129-phase1-shared-jointfailure-formal-s2026112957-r03'
PREVIOUS = core.RUN
WISIG_PID = 1005129


@contextmanager
def threaded_view_stream(channel, view, receiver, raw, workers):
    """Yield observations in physical packet order while the workers continue rendering."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield pool.map(partial(channel, view, receiver), enumerate(raw))


def threaded_views(channel, view, receiver, raw, workers):
    with threaded_view_stream(channel, view, receiver, raw, workers) as observations:
        return np.stack(list(observations))


def validate_reusable_clean(path, log):
    if 'JOINT_FORMAL_PREDICTED lora b200_2 clean 2000' not in log.read_text(encoding='utf-8'):
        raise ValueError('Prior clean result is incomplete')
    value = np.load(path, allow_pickle=False)
    core.validate_matrix({'clean': value}, ('clean',), count=core.LORA_N, classes=10)
    return value


def worker(runtime):
    with pilot.target_scope():
        return predict_lora(read(runtime))


@torch.no_grad()
def predict_lora(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet
    numerical_policy()
    root, project = Path(rt['run_root']), Path(rt['project'])
    previous = project/'runs'/PREVIOUS
    source, ids, decide = core.bind(rt, 'lora')
    if decide(source[np.asarray(ids[:2])]).shape != (5, 2):
        raise ValueError('No-query real-checkpoint formal smoke failed')
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main.w24_native_full import TARGET
    raw_smoke = np.stack([complex_packet(source[int(i)], 8192) for i in ids[:2]])
    expected = np.stack([joint.channel_job('practical_low_urban', 'b200_1', item) for item in enumerate(raw_smoke)])
    concurrent = threaded_views(joint.channel_job, 'practical_low_urban', 'b200_1', raw_smoke, rt['cpu_workers'])
    if not np.array_equal(expected, concurrent):
        raise ValueError('Threaded source channel differs from registered serial channel')
    print('JOINT_FORMAL_RETRY_REAL_CHECKPOINT_SMOKE lora PASS; threaded_channel_exact PASS', flush=True)
    target = project/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
    joint.target_contract(target)
    for receiver in TARGET:
        folder = root/'lora'/receiver
        folder.mkdir()
        raw = joint.native(target, receiver, core.LORA_N)
        for view in core.VIEWS:
            if receiver == 'b200_2' and view == 'clean':
                output = validate_reusable_clean(previous/'lora'/receiver/'clean.npy', previous/'lora-worker.log')
                core.save_array(folder/(view+'.npy'), output)
                print('JOINT_FORMAL_RETRY_REUSED', receiver, view, core.LORA_N, flush=True)
                continue
            observation = raw if view == 'clean' else threaded_views(joint.channel_job, view, receiver, raw, rt['cpu_workers'])
            output = np.concatenate([decide(observation[i:i+4]) for i in range(0, core.LORA_N, 4)], axis=1)
            core.validate_matrix({view: output}, (view,), count=core.LORA_N, classes=10)
            core.save_array(folder/(view+'.npy'), output)
            print('JOINT_FORMAL_RETRY_PREDICTED', receiver, view, core.LORA_N, flush=True)
    write(root/'lora'/'complete.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
          count_per_receiver=core.LORA_N, views=list(core.VIEWS), modes=list(core.modes_for('lora')),
          truth_read=False, candidate=core.PARENT,
          unavailable_exact_checkpoint_reference=['original fixed DURA v1 under LoRa contract']))


def alive_previous_wisig():
    try:
        cmdline = (Path('/proc')/str(WISIG_PID)/'cmdline').read_bytes().replace(b'\0', b' ')
    except FileNotFoundError:
        return False
    return PREVIOUS.encode() in cmdline and b'worker' in cmdline and b'wisig' in cmdline


def ready_previous_wisig(marker, *, alive):
    if alive:
        return False
    expected = dict(status='PREDICTIONS_FROZEN', splits=core.SPLITS, views=list(core.VIEWS),
                    modes=list(core.modes_for('wisig')), truth_read=False, candidate=core.PARENT)
    try:
        frozen = read(marker)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError('Original WiSig worker exited without a complete prediction marker') from error
    if frozen != expected:
        raise ValueError('Original WiSig completed matrix contract differs')
    return True


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    previous = project/'runs'/PREVIOUS
    root.mkdir(exist_ok=False)
    (root/'lora').mkdir()
    try:
        available = [gpu for gpu in free_gpus() if gpu in rt['allowed_gpus']]
        if not available:
            raise RuntimeError('No registered GPU has 8192 MiB free')
        gpu = available[0]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'lora-worker.log').open('x', encoding='utf-8') as out:
            job = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime)],
                                   env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        copied = False
        while True:
            code = job.poll()
            if code is not None and code != 0:
                raise RuntimeError(f'LoRa formal technical retry failed: {code}')
            alive = alive_previous_wisig()
            finished = ready_previous_wisig(previous/'wisig'/'complete.json', alive=alive)
            if finished and not copied:
                shutil.copytree(previous/'wisig', root/'wisig')
                copied = True
            write(root/'state.json', dict(status='TARGET_PREDICTING', lora_worker=job.pid if code is None else None,
                  gpu=gpu, lora_complete=code == 0, wisig_source_run=PREVIOUS, wisig_original_pid=WISIG_PID,
                  wisig_complete=copied, target_truth_read=False), exclusive=False)
            if code == 0 and copied:
                break
            time.sleep(10)
        core.verify_complete(root, project)
        write(root/'state.json', dict(status='ALL_FORMAL_PREDICTIONS_FROZEN', target_truth_read=False,
              datasets=['lora','wisig'], views=list(core.VIEWS), wisig_source_run=PREVIOUS,
              reused_lora='b200_2/clean'), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_truth_read=False), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    data = releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
        lora_frozen_root=str(runs/pilot.candidate.PARENT), allowed_gpus=[2,5], cpu_workers=4,
        external_releases=[str(runs/core.PARENT), str(runs/PREVIOUS), str(releases/REFERENCE), str(data),
                           str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        actions.add_parser(action).add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
