"""Choose one shared restoration structure on matched lawful source packets."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_complex_direction_screen as complex_fit
from experiments.pamf_lora_main import unified_repetition_gain_screen as gain_fit


MODULE = 'experiments.pamf_lora_main.unified_formal_selection'
RUN = '20261201-phase1-unified-formal-selection-s2026120121-r01'
SEED, PACKETS = 2026120121, 256
replica = gain_fit.previous
joint = replica.joint
GPUS, BATCH = joint.GPUS, joint.previous.BATCH
VIEWS = joint.window_screen.VIEWS
CANDIDATES = ('joint_clock', 'replica', 'repeat_gain', 'gain_control', 'continuous', 'complex_direction')
LOW = 'practical_low_urban'


def used_rows(ids):
    fit, previous = joint.previous.fit_and_used(ids)
    panels = [runner.partition(ids)[1] for runner in
              (joint.previous, joint, replica, gain_fit, complex_fit)]
    return fit, np.concatenate((previous, *panels))


def partition(ids, *, used=None):
    if used is None:
        _, used = used_rows(ids)
    available = ids[~np.isin(ids, used)]
    return np.random.default_rng(SEED).choice(available, PACKETS, replace=False)


def artifact(project, dataset, run, commit):
    folder = project / 'runs' / run / dataset
    proof = read(folder / 'fit.json')
    expected = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=commit, fit_source_u=2560,
                    source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Unverified legal source checkpoint {run}/{dataset}')
    payload = torch.load(folder / 'model.pt', weights_only=True, map_location='cpu')
    if payload['proof'] != proof:
        raise ValueError(f'Checkpoint does not match source proof {run}/{dataset}')
    return payload


def restorers(runtime, dataset, device):
    project = Path(runtime['project'])
    clock = joint.UnifiedJointClockRestorer().to(device)
    replica.load_parent(SimpleNamespace(parent=clock), runtime, dataset)
    repeated = replica.UnifiedReplicaCoherenceRestorer().to(device).eval().requires_grad_(False)
    repeated.load_state_dict(artifact(project, dataset, replica.RUN, '4b0ec1b445b7f978eded8b2a083ae472046bb580')['model'])
    gains = gain_fit.UnifiedRepetitionGainRestorer().to(device).eval().requires_grad_(False)
    weights = artifact(project, dataset, gain_fit.RUN, '8c6c05f332742a239b33e9d79a27822e84e7c2d6')
    gains.load_state_dict(weights['model'])
    control = deepcopy(gains.head)
    control.load_state_dict(weights['control'])
    continuous = joint.checkpoint.load_model(project, dataset, device)
    direction = complex_fit.UnifiedComplexDirectionRestorer().to(device).eval().requires_grad_(False)
    direction.load_state_dict(artifact(project, dataset, complex_fit.RUN, '9eba55baf59f8747f7cef42b048245f32f6671e4')['model'])

    def options(raw):
        basis = gains.prepare(raw)
        return (clock(raw), repeated(raw), gains.correct(basis, gains.head, True)[0],
                gains.correct(basis, control, False)[0], continuous(raw), direction(raw))
    return options


def evidence_rank(screens):
    def values(s, candidate):
        return {view: row[candidate]['recovered'] - row[candidate]['lost'] for view, row in s['views'].items()}
    rankings = {}
    for name in CANDIDATES:
        rows = [values(screen, name) for screen in screens]
        clean = min(row['clean'] for row in rows)
        totals = [sum(row[view] for view in VIEWS[1:]) for row in rows]
        low = min(row[LOW] for row in rows)
        rankings[name] = dict(clean_min=clean, worst_six_sum=min(totals), pooled_six_sum=sum(totals),
                              low_min=low, meets_clean=clean >= -2)

    def order(name):
        q = rankings[name]
        return (q['meets_clean'], 0 if q['meets_clean'] else q['clean_min'], q['worst_six_sum'], q['low_min'],
                q['pooled_six_sum'], q['clean_min'])
    return max(CANDIDATES, key=order), rankings


@torch.no_grad()
def score(options, teacher, inputs, batch):
    scores = {}
    for name, observations in inputs.items():
        pieces = []
        for raw in observations.split(batch):
            logits = teacher(torch.cat((raw, *options(raw))))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite source selection score')
            pieces.append(logits.argmax(1).reshape(len(CANDIDATES) + 1, len(raw)).transpose(0, 1))
        scores[name] = torch.cat(pieces)
    reference = scores['clean'][:, 0]
    views = {}
    for name, prediction in scores.items():
        correct = prediction == reference[:, None]
        views[name] = {arm: joint.metrics.counts(correct[:, 0], readout)
                       for arm, readout in zip(('raw', *CANDIDATES), correct.unbind(1), strict=True)}
    return views


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered source selection worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    ids = partition(np.asarray(ids))
    packets = joint.source_io.packet_arrays(source, ids, dataset)
    ref = joint.source_io.unit_iq(packets)
    teach = joint.source_teacher(rt, dataset)
    options = restorers(rt, dataset, ref.device)
    if not all(bool(q.isfinite().all()) for q in options(ref[:1])) or not bool(teach(ref[:1]).isfinite().all()):
        raise FloatingPointError('Nonfinite frozen source smoke')
    print('UNIFIED_FORMAL_SELECTION_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    half = len(ids) // 2
    portions = (slice(None, half), slice(half, None))
    jobs = [(packets[i], ids[i], view) for view in VIEWS[1:] for i in portions]
    practical = joint.window_screen.simulate_batches(jobs, dataset, spawn)
    inputs = {'clean': ref, **{view: joint.as_complex(np.concatenate(practical[2*i:2*i+2]))
                              for i, view in enumerate(VIEWS[1:])}}
    simulated = time.monotonic()
    views = score(options, teach, inputs, BATCH[dataset])
    result = dict(status='SOURCE_SELECTION_READY', dataset=dataset, code_commit=rt['code_commit'],
                  packets=len(ids), source_role='U_s', target_reads=0, source_v_reads=0,
                  source_tx_reads=0, seed=SEED, simulation_seconds=simulated-started,
                  score_seconds=time.monotonic()-simulated, views=views)
    joint.training.write_atomic(Path(rt['run_root']) / dataset / 'selection.json', result)
    print('UNIFIED_FORMAL_SELECTION_READY', dataset, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    results = [read(root / side / 'selection.json') for side in GPUS]
    if any(row['status'] != 'SOURCE_SELECTION_READY' or row['packets'] != PACKETS for row in results):
        raise ValueError('Expected both matched lawful source panels')
    selected, rankings = evidence_rank(results)
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', selected=selected, rankings=rankings))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
