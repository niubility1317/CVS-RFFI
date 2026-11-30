"""Screen complex phase averaging of the same source-frozen physical correction."""

import argparse
from itertools import product
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.data import sample_id
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, as_complex


RUNS = {'lora': '20261130-phase1-lora-phase-average-s2026115225-r01',
        'wisig': '20261130-phase1-wisig-phase-average-s2026115233-r01'}
PARENTS = {'lora': paired.APERTURE_RUN, 'wisig': paired.SHAPE_RUNS['wisig']}
SEEDS = {'lora': 2026115225, 'wisig': 2026115233}
RX = {'lora': 'rtl_7', 'wisig': 'index-5'}
COUNTS = dict.fromkeys(RUNS, 1200)
WISIG_RX_INDEX = 5
WISIG_ROLE = '20261123-phase1-wisig-r69-paired-main-m6-r01/full_views/cross_rx/manifest.json'
PHASES = (1, 1j, -1, -1j)


def phase_average(anchor, observed, physical, gain):
    corrections = []
    single = None
    for rotation in PHASES:
        receive = observed * rotation
        base = anchor * rotation
        waveform, _ = gain(base, receive, physical(receive))
        if rotation == 1:
            single = waveform
        corrections.append((waveform - base) * rotation.conjugate())
    correction = torch.stack(corrections).mean(0)
    relative = torch.linalg.vector_norm(correction, dim=-1) / torch.linalg.vector_norm(anchor, dim=-1).clamp_min(1e-12)
    dose = (relative / paired.SHAPE_LIMIT).clamp(0, 1)
    return anchor + correction, single, dose


def receiver_indices(ids, receiver):
    slots = product(range(6), range(4), range(1000))
    # The registered role recipe enumerates slots. Only opaque IDs and RX survive;
    # neither target truth nor a per-TX index is opened or written.
    group = {sample_id('ManySig', slot, receiver, day, 1, packet) for slot,day,packet in slots}
    positions = np.flatnonzero(np.isin(ids, tuple(group)))
    if ids.shape != (168000,) or len(positions) != 24000 or len(set(ids[positions])) != 24000:
        raise ValueError('Registered WiSig receiver ID coverage differs')
    return positions


def panel(rt):
    dataset = rt['dataset']
    receiver, count, seed = RX[dataset], COUNTS[dataset], SEEDS[dataset]
    rng = np.random.default_rng(seed)
    if dataset == 'lora':
        columns = dict(blind_order_indices=rng.choice(2000, count, replace=False).tolist())
    else:
        runs = Path(rt['project'])/'runs'
        role = read(runs/WISIG_ROLE)
        if role['count'] != 126000 or role['target_rxs'] != [0, 2, 5, 7, 9, 10, 11]:
            raise ValueError('Expected registered WiSig Main cross-receiver role')
        ids = np.load(runs/screen.REFERENCE/'physical_ids.npy', allow_pickle=False)
        positions = rng.choice(receiver_indices(ids, WISIG_RX_INDEX), count, replace=False)
        columns = dict(physical_ids=ids[positions].tolist(), reference_indices=positions.tolist())
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=receiver,
                count=count, seed=seed, historic_exposure=True, **columns)


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset = rt['dataset']
    runs, root = Path(rt['project'])/'runs', Path(rt['run_root'])
    chosen = panel(rt)
    write(root/'panel.json', chosen)
    parent = PARENTS[dataset]
    checkpoint = paired.fitted_checkpoint(dict(rt, run_id=parent, run_root=str(runs/parent)))
    joint, source, allowed, anchor, physical, reader = paired.models(rt, load_reader=True)
    gain, physical = paired.load_fitted_branch(checkpoint, physical)

    def classify(raw):
        observed = as_complex(raw)
        base = anchor(observed)
        candidate, single, dose = phase_average(base, observed, physical, gain)
        return reader(candidate), reader(base), np.asarray(dose.tolist(), dtype=np.float32), reader(single)

    if classify(source[allowed[:2]])[0].shape != (2,):
        raise ValueError('Expected a real-source checkpoint smoke before test')
    print('SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
    views = screen.lora_observations(rt, chosen, joint) if dataset=='lora' else screen.wisig_observations(rt, chosen)
    batch = 8 if dataset=='lora' else 64
    output = {}
    for view, signals in views:
        batches = [classify(signals[i:i+batch]) for i in range(0, len(signals), batch)]
        for key, rows in zip((view,'anchor_'+view,'dose_'+view,'single_'+view), zip(*batches, strict=True), strict=True):
            output[key] = np.concatenate(rows)
        print('PHASE_AVERAGE_PREDICTED', dataset, view, len(signals), flush=True)
    validate_single(output, dataset)
    screen.write_predictions(root, dataset, RX[dataset], COUNTS[dataset], output)


def validate_single(output, dataset):
    for view in screen.VIEWS:
        values = output['single_'+view]
        classes = 10 if dataset=='lora' else 6
        if values.shape != (COUNTS[dataset],) or values.dtype != np.int16 or ((values<0)|(values>=classes)).any():
            raise ValueError('Expected complete single-orientation reference predictions')


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected phase average screen')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = paired.GPU[dataset]
        free = dict(line.replace(' ', '').split(',') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True).splitlines())
        if int(free[str(gpu)]) < 8192:
            raise RuntimeError('Insufficient GPU memory for the registered inference')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x', encoding='utf8') as log:
            worker = subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'predict',str(runtime)],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='PREDICT', pid=worker.pid, gpu=gpu))
            if worker.wait():
                raise RuntimeError('Prediction failed. Preserve partial artifacts.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora, score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring with an unused output is required')
    dataset = args.dataset
    other = 'wisig' if dataset=='lora' else 'lora'
    frozen = dict(receivers=RX, counts=COUNTS, seeds=SEEDS)
    chosen, pred = screen.frozen(args.screen, dataset, **frozen)
    _, other_pred = screen.frozen(args.other_screen, other, **frozen)
    validate_single(pred,dataset)
    validate_single(other_pred,other)
    compare = score_lora if dataset=='lora' else score_wisig
    candidate = {v:pred[v] for v in screen.VIEWS}
    additional = {key:{v:pred[key+'_'+v] for v in screen.VIEWS} for key in ('anchor','single')}
    result = compare(args, chosen, candidate, additional=additional)
    result['mean_correction_fraction_of_cap'] = {v:float(pred['dose_'+v].mean()) for v in screen.VIEWS}
    write(args.output, result)


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = RUNS[dataset]
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset == 'lora':
        external = [full, runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release']
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        external = source_paths(project) + [runs/screen.REFERENCE, runs/WISIG_ROLE]
        extras = ('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(full/'data/target'), external_releases=[*map(str,external),str(runs/PARENTS[dataset])])
    release(repo, output, rt, ssh_config, archive_extras=extras)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key, type=Path, required=True)
    for key in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+key, type=Path, required=key in ('screen','other-screen','output'))
    for command in (pub,truth):
        command.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action == 'score':
        score(args)
    elif args.action == 'dispatch':
        dispatch(args.runtime)
    else:
        predict(read(args.runtime))
