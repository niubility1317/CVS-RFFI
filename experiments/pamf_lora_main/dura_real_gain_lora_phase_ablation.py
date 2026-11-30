"""Same-packet comparison of two frozen LoRa losses at matched correction RMS."""

import argparse
from copy import deepcopy
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired_run
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, as_complex


RUN = '20261130-phase1-lora-matched-phase-ablation-s2026115201-r01'
PARENTS = (paired_run.SHAPE_RUNS['lora'], paired_run.APERTURE_RUN)
ARMS = ('full_complex', 'full_radial', 'full_matched', 'w24_complex', 'w24_radial', 'w24_matched', 'anchor')
RX, COUNT, SEED = paired_run.APERTURE_RX, paired_run.APERTURE_COUNT, paired_run.APERTURE_SEED
GPU = paired_run.GPU['lora']


def phase_controls(anchor, wave):
    """Keep the anchor FFT phase and scale the complex control to equal RMS."""
    correction = wave - anchor
    a = torch.fft.fft(anchor, norm='ortho')
    d = torch.fft.fft(correction, norm='ortho')
    power = a.abs().square()
    floor = torch.finfo(power.dtype).tiny
    gain = ((d * a.conj()).real / power.clamp_min(floor)).clamp_min(-1.)
    radial = torch.fft.ifft(a * gain, norm='ortho')
    radial_norm = torch.linalg.vector_norm(radial, dim=-1, keepdim=True)
    original_norm = torch.linalg.vector_norm(correction, dim=-1, keepdim=True)
    matched = correction * (radial_norm / original_norm.clamp_min(floor)).clamp_max(1.)
    return anchor + radial, anchor + matched


def read_parent(root):
    return screen.frozen(root, 'lora', receivers={'lora': RX}, counts={'lora': COUNT}, seeds={'lora': SEED})


def validate_predictions(matrix):
    if set(matrix) != set(screen.VIEWS):
        raise ValueError('Expected the two registered LoRa views')
    for value in matrix.values():
        if value.shape != (len(ARMS), COUNT) or value.dtype != np.int16 or ((value < 0) | (value >= 10)).any():
            raise ValueError('Incomplete LoRa phase ablation predictions')


@torch.no_grad()
def predict(rt):
    numerical_policy()
    runs, root = Path(rt['project'])/'runs', Path(rt['run_root'])
    panel, prior = read_parent(runs/PARENTS[1])
    write(root/'panel.json', panel)
    checkpoints = [paired_run.fitted_checkpoint(dict(rt, run_id=name, run_root=str(runs/name)))
                   for name in PARENTS]
    joint, source, allowed, anchor, physical, reader = paired_run.models(rt, load_reader=True)
    bodies = (physical, deepcopy(physical))
    branches = [paired_run.load_fitted_branch(cp, body) for cp, body in zip(checkpoints, bodies, strict=True)]

    def classify(raw):
        observed = as_complex(raw)
        base = anchor(observed)
        waves = []
        for gain, body in branches:
            wave, _ = gain(base, observed, body(observed))
            waves.extend((wave, *phase_controls(base, wave)))
        return np.stack([reader(wave) for wave in (*waves, base)])

    if classify(source[allowed[:2]]).shape != (len(ARMS), 2):
        raise ValueError('Expected all real-checkpoint source smoke decisions')
    print('SOURCE_NO_QUERY_SMOKE_PASS lora', flush=True)
    matrix = {}
    for view, raw in screen.lora_observations(rt, panel, joint):
        values = np.concatenate([classify(raw[i:i+8]) for i in range(0, len(raw), 8)], axis=1)
        if not np.array_equal(values[3], prior[view]) or not np.array_equal(values[-1], prior['anchor_'+view]):
            raise ValueError('Failed exact replay of the frozen W24 and anchor decisions')
        matrix[view] = values
        print('PHASE_ABLATION_PREDICTED', view, len(raw), flush=True)
    validate_predictions(matrix)
    with (root/'screen.npz').open('xb') as stream:
        np.savez(stream, **matrix)
    write(root/'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', arms=list(ARMS), views=list(screen.VIEWS),
        receiver=RX, count=COUNT, weights=list(PARENTS), target_fitting=False, target_truth_read=False))


def dispatch(runtime):
    rt = read(runtime)
    if (rt['run_id'], rt['dataset']) != (RUN, 'lora'):
        raise ValueError('Unexpected ablation scope')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = dict(line.replace(' ', '').split(',') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True).splitlines())
        if int(free[str(GPU)]) < 8192:
            raise RuntimeError('Insufficient GPU memory for the two frozen branches')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x', encoding='utf8') as log:
            worker = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='PREDICT', pid=worker.pid, gpu=GPU))
            if worker.wait():
                raise RuntimeError('Prediction failed. Preserve partial artifacts.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=GPU), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    predictions['w24_radial'] = predictions.pop('candidate')
    contrasts = [(a, b) for a in ARMS[:-1] for b in ('real_gain', 'dura')]
    contrasts.extend((f'{p}_{a}', f'{q}_{b}') for p, a, q, b in (
        ('w24','complex','full','complex'), ('w24','radial','full','radial'),
        ('full','radial','full','matched'), ('w24','radial','w24','matched')))
    accuracy = {arm:{view:100.*float((z==labels).mean()) for view,z in values.items()}
                for arm,values in predictions.items()}
    pairs = {f'{a}_vs_{b}':{v:paired(predictions[a][v], predictions[b][v], labels, seed)
                          for v in screen.VIEWS} for a,b in contrasts}
    return dict(status='DEVELOPMENT_ABLATION_SCORED', dataset=dataset, receiver=receiver, count=len(labels),
                truth_last=True, previously_scored_panel=True, formal_acceptance_complete=False,
                accuracy_percent=accuracy, paired=pairs)


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU-only scoring with an unused output is required')
    original, prior = read_parent(args.original)
    marker, panel = read(args.screen/'screen-frozen.json'), read(args.screen/'panel.json')
    expected = dict(status='PREDICTIONS_FROZEN', arms=list(ARMS), views=list(screen.VIEWS), receiver=RX,
                    count=COUNT, weights=list(PARENTS), target_truth_read=False, target_fitting=False)
    if marker != expected or panel != original:
        raise ValueError('All ablation predictions must freeze on the registered exposed panel')
    with np.load(args.screen/'screen.npz', allow_pickle=False) as archive:
        matrix = {v:archive[v].copy() for v in archive.files}
    validate_predictions(matrix)
    if any(not np.array_equal(matrix[v][3],prior[v]) or not np.array_equal(matrix[v][-1],prior['anchor_'+v])
           for v in screen.VIEWS):
        raise ValueError('W24 or anchor replay differs')
    outputs = {name:{v:matrix[v][i] for v in screen.VIEWS} for i,name in enumerate(ARMS)}
    result = score_lora(args, panel, outputs.pop('w24_radial'), additional=outputs, summarize=summarize)
    write(args.output, result)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    external = [full, runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', *(runs/r for r in PARENTS)]
    rt.update(dataset='lora', run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              native_target_root=str(full/'data/target'), external_releases=list(map(str,external)))
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    for name, keys in (('publish',('repo','output','context','ssh-config')),
                       ('score',('screen','original','control-root','historical-root','dataset-root','output'))):
        stage = sub.add_parser(name)
        for key in keys:
            stage.add_argument('--'+key, type=Path, required=True)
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
