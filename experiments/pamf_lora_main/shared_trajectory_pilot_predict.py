"""Freeze Innovation R17 trajectory readouts on the existing development panel."""

import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.evaluation import handle
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_fullfusion_target as panel
from experiments.pamf_lora_main import shared_jointfailure_target as archived
from experiments.pamf_lora_main import shared_r17_pair_formal as r17
from experiments.pamf_lora_main import shared_scratch_train as source_run
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


RUN = '20261130-phase1-shared-trajectory-pilot-s2026112979-r01'
MODULE = 'experiments.pamf_lora_main.shared_trajectory_pilot_predict'
VIEWS = panel.VIEWS
EXIT_MODES = ('coarse', 'map1', 'map2', 'map3', 'final')
ROWS = {'lora': (panel.LORA_N, 10, 4), 'wisig': (panel.WISIG_N, 6, 32)}
_VARIANT = r17.VARIANTS['innovation']
CANDIDATE_RUNS = {'lora': _VARIANT['candidate'].RUN, 'wisig': _VARIANT['wisig']}
CANDIDATE_SEED = _VARIANT['candidate'].SEED


def modes_for(dataset):
    if dataset not in ROWS:
        raise ValueError('Expected a registered trajectory dataset')
    return (*panel.modes_for(dataset)[:-1], *EXIT_MODES)


def marker(dataset):
    count, _, _ = ROWS[dataset]
    return dict(status='PREDICTIONS_FROZEN', dataset=dataset, views=list(VIEWS),
                modes=list(modes_for(dataset)), count=count, truth_read=False, target_fit=False,
                receiver=panel.LORA_RX if dataset == 'lora' else panel.WISIG_RX,
                controls_from=archived.RUN, candidate=CANDIDATE_RUNS[dataset], seed=CANDIDATE_SEED)


def validate_matrix(matrix, rows, count, classes):
    if (matrix.shape != (rows, count) or matrix.dtype != np.int16 or
            matrix.min() < 0 or matrix.max() >= classes):
        raise ValueError('Invalid trajectory prediction matrix')


def read_frozen(root, dataset):
    folder = root/dataset
    if read(folder/'frozen.json') != marker(dataset):
        raise ValueError(f'Wrong frozen trajectory marker for {dataset}')
    with np.load(folder/'predictions.npz', allow_pickle=False) as archive:
        if set(archive.files) != {'ids', *VIEWS}:
            raise ValueError(f'Wrong frozen trajectory views for {dataset}')
        ids = archive['ids']
        values = {view: archive[view] for view in VIEWS}
    count, classes, _ = ROWS[dataset]
    if ids.shape != (count,) or ids.dtype.kind not in 'iuSU' or len(set(ids.tolist())) != count:
        raise ValueError(f'Wrong frozen trajectory ID coverage for {dataset}')
    if dataset == 'lora' and not np.array_equal(ids, np.arange(panel.LORA_START, panel.LORA_START+count)):
        raise ValueError('Frozen LoRa positions differ from the registered panel')
    for matrix in values.values():
        validate_matrix(matrix, len(modes_for(dataset)), count, classes)
    return ids, values


def frozen_pair(root, controls_root=None):
    """Return both fixed matrices after checking the shared closure marker."""
    status = read(root/'state.json')
    if (status.get('status') != 'ALL_TRAJECTORY_PREDICTIONS_FROZEN' or
            status.get('run_id') != RUN or status.get('target_truth_read') is not False):
        raise ValueError('Both trajectory datasets must freeze before scoring')
    result = {dataset: read_frozen(root, dataset) for dataset in ROWS}
    if controls_root is not None:
        with archived.target_scope():
            controls = panel.frozen_pair(controls_root)
        for dataset, (ids, values) in result.items():
            previous_ids, previous = controls[dataset]
            if (not np.array_equal(ids, previous_ids) or
                    any(not np.array_equal(values[view][:4], previous[view][:4]) for view in VIEWS)):
                raise ValueError(f'Frozen trajectory controls differ for {dataset}')
    return result


def decide(batch, model, teacher, classes, *, require_final_parity=False):
    signal = as_complex(batch)
    trajectory = model(signal, return_trajectory=True)
    if (tuple(trajectory) != ('raw', *EXIT_MODES) or
            (trajectory['raw'] is not signal and not torch.equal(trajectory['raw'], signal)) or
            any(value.shape != signal.shape for value in trajectory.values()) or
            not torch.isfinite(torch.stack(tuple(trajectory.values()))).all()):
        raise ValueError('Invalid native waveform trajectory')
    logits = [teacher(value) for value in trajectory.values()]
    if any(value.shape != (len(signal), classes) for value in logits):
        raise ValueError('Invalid frozen default-head logits')
    logits = torch.stack(logits)
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite frozen default-head logits')
    if require_final_parity:
        standard = model(signal)
        if not torch.allclose(trajectory['final'], standard, atol=1e-5, rtol=1e-5):
            raise ValueError('The trajectory final waveform differs from standard inference')
        standard_logits = teacher(standard)
        if (standard_logits.shape != logits[-1].shape or not torch.isfinite(standard_logits).all() or
                not torch.equal(logits[-1].argmax(1), standard_logits.argmax(1))):
            raise ValueError('The trajectory final decisions differ from standard inference')
    return logits.argmax(-1).cpu().numpy().astype(np.int16, copy=False)


def load_candidate(project, dataset):
    with r17.scope('innovation'):
        return r17.load_candidate(project, dataset)


def lora_panel(project):
    from experiments.pamf_lora_main import w24_joint_pamf as joint

    target = project/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
    joint.target_contract(target)
    start, count = panel.LORA_START, panel.LORA_N
    received = joint.native(target, panel.LORA_RX, joint.LIMIT)[start:start+count]
    positions = np.arange(start, start+count, dtype=np.int64)

    def observations(view):
        return np.stack([joint.channel_job(view, panel.LORA_RX, item)
                         for item in enumerate(received, start=start)])

    return positions, observations


def wisig_panel(project):
    parent = project/'runs'/'20261123-phase1-wisig-r69-paired-main-m6-r01'/'full_views'/'cross_rx'
    cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
               'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
    manifest, all_ids, positions = handle(parent, cfg['classes'])
    if manifest['channel'] != 'full/post_sync/noeq' or panel.WISIG_RX not in manifest['target_rxs']:
        raise ValueError('Wrong registered WiSig cross_rx observation contract')
    blind = panel.wisig_target_indices(len(all_ids))
    selection = blind if positions is None else positions[blind]

    def observations(view):
        path = (Path(manifest['clean_ref']) if view == 'clean' else
                Path(manifest['observations_root'])/(view+'.npy'))
        observed = np.load(path, mmap_mode='r', allow_pickle=False)
        if observed.shape[1:] != (2, 256) or observed.dtype != np.float32:
            raise ValueError('Wrong registered WiSig target IQ')
        return observed[selection]

    return all_ids[blind].copy(), observations


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Expected the registered trajectory worker and GPU')
    project, root = Path(rt['project']), Path(rt['run_root'])
    numerical_policy()
    source, ids = source_run.source_data(rt, dataset)
    teacher = source_teacher(rt, dataset)
    model = load_candidate(project, dataset)
    count, classes, batch_size = ROWS[dataset]
    smoke = decide(source[np.asarray(ids[:2])], model, teacher, classes, require_final_parity=True)
    validate_matrix(smoke, 1+len(EXIT_MODES), 2, classes)
    print('TRAJECTORY_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)

    with archived.target_scope():
        archived_ids, previous = panel.frozen_pair(project/'runs'/archived.RUN)[dataset]
    ids, observations = (lora_panel if dataset == 'lora' else wisig_panel)(project)
    if not np.array_equal(ids, archived_ids):
        raise ValueError(f'Registered {dataset} IDs differ from the archived controls')
    values = {}
    for view in VIEWS:
        received = observations(view)
        trajectory = np.concatenate([decide(received[start:start+batch_size], model, teacher, classes)
                                     for start in range(0, count, batch_size)], axis=1)
        validate_matrix(previous[view], len(panel.MODES), count, classes)
        validate_matrix(trajectory, 1+len(EXIT_MODES), count, classes)
        if not np.array_equal(trajectory[0], previous[view][0]):
            raise ValueError(f'Current default-head raw predictions differ from the archived {dataset}/{view} control')
        values[view] = np.concatenate((previous[view][:4], trajectory[1:]), axis=0)
        print('TRAJECTORY_PANEL_VIEW_PREDICTED', dataset, view, count, flush=True)

    out = root/dataset
    out.mkdir(exist_ok=False)
    with (out/'predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, **values)
    write(out/'frozen.json', marker(dataset))


def dispatch(runtime):
    rt = read(runtime)
    gpu = rt['gpu']
    if rt['run_id'] != RUN or type(gpu) is not int or gpu < 0:
        raise ValueError('Expected the registered trajectory run and GPU')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    state = dict(run_id=RUN, gpu=gpu, target_truth_read=False)
    try:
        if gpu not in free_gpus():
            raise RuntimeError('The registered GPU lacks the required free memory')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        for dataset in ROWS:
            with (root/(dataset+'.log')).open('x', encoding='utf-8') as log:
                job = subprocess.Popen([rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                                       env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(state, status='RUNNING', dataset=dataset, worker=job.pid),
                      exclusive=False)
                if job.wait():
                    raise RuntimeError(f'{dataset} trajectory worker failed')
            read_frozen(root, dataset)
        write(root/'state.json', dict(state, status='ALL_TRAJECTORY_PREDICTIONS_FROZEN',
                                      datasets=list(ROWS), views=list(VIEWS)), exclusive=False)
        print('ALL_TRAJECTORY_PREDICTIONS_FROZEN', flush=True)
    except Exception as error:
        write(root/'state.json', dict(state, status='FAILED', error=str(error)), exclusive=False)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    child = actions.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('dataset', choices=tuple(ROWS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
