"""Screen a shared recovery-stage correction on truth-blind Phase1 source V."""

import argparse
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_inherited_v_truth as validation
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_anchored_spectral_probe import load_anchor
from experiments.pamf_lora_main.unified_inherited_fusion import route_iq
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_stage_refinement_source'
RUN = '20261201-phase1-unified-stage-refinement-source-s2026120301-r02'
SEED = 2026120301
GPUS = {'lora': 1, 'wisig': 5}
BATCH = {'lora': 8, 'wisig': 32}
COUNT = {'lora': 1200, 'wisig': 1800}
VIEWS = validation.VIEWS
STRENGTHS = {'coarse': 0., 'half': .5, 'one_and_half': 1.5}
READOUTS = ('direct', 'old_fusion', 'guarded_full', *STRENGTHS, 'full')


def runtime_spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable source refinement run')
    return rt, project, root


def lora_rows(rx, previous):
    rng = np.random.default_rng(SEED)
    new = np.ones(len(rx), dtype=bool)
    new[previous] = False
    return np.sort(np.concatenate([
        rng.choice(np.flatnonzero(new & (rx == name)), COUNT['lora'] // len(validation.SOURCE), replace=False)
        for name in validation.SOURCE
    ]))


def lora_observations(project, spawn_paths, observe):
    from experiments.pamf_lora_main import w24_joint_pamf as reference

    source = validation.lora_source(project)
    contract = reference.source_contract(source)
    old, _, _ = reference.panel(source, contract)
    iq, rx, ids, _ = reference.source_role(source, contract, 'V')
    rows = lora_rows(rx, old)
    jobs = [(int(i), rx[i], iq[i]) for i in rows]
    return ids[rows], rx[rows], np.full(len(rows), 'unavailable'), validation.lora_views(
        reference, jobs, spawn_paths, observe)


def stage_readouts(model, anchor, received):
    paired = received.ndim == 3
    raw = complex_iq(received) if paired else received
    local, quality, local_coarse = model.packet(raw, static_band=True, return_coarse=True)
    posterior, measurement, valid, posterior_coarse = model.physical.solve(
        raw, reuse_innovation=True, return_coarse=True)
    branches = model.branch_features(raw, local, quality, posterior, measurement.sigma)
    weights = model.gate(branches.features)
    _, old = route_iq(*branches[:3], weights, 'raw_protection')
    guarded = torch.where(old == 0, 0, anchor)
    coarse = (local_coarse, posterior_coarse)[anchor - 1]
    full = (local, posterior)[anchor - 1]
    correction = full - coarse
    half = coarse + .5 * correction
    one_and_half = full + .5 * correction
    waveforms = (raw, local, posterior, coarse, half, one_and_half)
    if paired:
        waveforms = tuple(pair(waveform) for waveform in waveforms)
    valid = valid & torch.isfinite(weights).all() & torch.stack([
        torch.isfinite(waveform).all() for waveform in waveforms
    ]).all()
    return (*waveforms, old, guarded, valid)


def predict_batches(graph, teacher, side, anchor, values):
    result = []
    for start in range(0, len(values), BATCH[side]):
        raw = validation.as_complex(values[start:start + BATCH[side]])
        native = pair(raw) if side == 'wisig' else raw
        *waveforms, old, guarded, valid = graph(native)
        if not bool(valid):
            raise FloatingPointError('Nonfinite source stage or posterior variance')
        if any(x.shape != native.shape or x.dtype != native.dtype for x in waveforms):
            raise ValueError('Recovery changed the native layout')
        iq = torch.cat(waveforms)
        if native.ndim == 3:
            iq = complex_iq(iq)
        logits = teacher(iq)
        classes = validation.CLASSES_PER_SIDE[side]
        if logits.shape != (len(waveforms) * len(raw), classes) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid outputs of the frozen source reader')
        labels = logits.argmax(1).reshape(len(waveforms), len(raw))
        prediction = torch.stack((labels[0], labels.gather(0, old[None])[0],
                                  labels.gather(0, guarded[None])[0], *labels[3:], labels[anchor]))
        # Keep arrays owned by this NumPy runtime when using archived readers.
        result.append(np.asarray(prediction.cpu().tolist(), dtype=np.int16))
    return np.concatenate(result, axis=1)


@torch.no_grad()
def worker(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered source refinement GPU')
    started = time.monotonic()
    numerical_policy()
    route = validation.route
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    anchor = load_anchor(project, side)
    teacher = route.joint.source_teacher(rt, side)
    model = route.load_model(project, side, torch.device('cuda'))
    graph = GraphCache(partial(stage_readouts, model, anchor), validator=validate_native_iq)
    observe = partial(predict_batches, graph, teacher, side, anchor)

    smoke = route.joint.source_io.packet_arrays(source, np.asarray(ids)[:2], side)
    raw = validation.as_complex(smoke)
    native = pair(raw) if side == 'wisig' else raw
    waveforms = graph(native)
    _, local, posterior, weights = route.parent.checked_forward(model, raw, side)
    original, choices = route_iq(raw, local, posterior, weights, 'raw_protection')
    for optimized, expected in zip(waveforms[:3], (raw, local, posterior), strict=True):
        torch.testing.assert_close(optimized, pair(expected) if side == 'wisig' else expected,
                                   rtol=3.e-4, atol=2.e-5)
    torch.testing.assert_close(waveforms[-3], choices)
    expected = np.asarray(teacher(original).argmax(1).cpu().tolist(), dtype=np.int16)
    if not np.array_equal(observe(smoke)[READOUTS.index('old_fusion')], expected):
        raise ValueError('Graph smoke changed legacy decisions')
    print('SOURCE_STAGE_REAL_CHECKPOINT_SMOKE', side, 'PASS', flush=True)

    if side == 'lora':
        ids, rx, days, views = lora_observations(project, spawn, observe)
    else:
        _, cache = validation.wisig_config(project)
        ids, rx, days = (validation.load_array(cache, name) for name in ('physical_ids', 'rx', 'day'))
        if not np.all(validation.load_array(cache, 'roles') == 'V'):
            raise ValueError('Unexpected role in the WiSig validation set')
        views = ((view, observe(validation.load_array(cache, view))) for view in VIEWS)
    matrix = {}
    for view, pred in views:
        matrix[view] = pred
        print('SOURCE_STAGE_PREDICTED', side, view, pred.shape[1], flush=True)
    folder = root / side
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, decisions=np.stack([matrix[view] for view in VIEWS]))
    write(folder / 'predictions-frozen.json', dict(
        status='SOURCE_STAGE_PREDICTIONS_FROZEN', dataset=side, source_role='V', count=len(ids),
        views=list(VIEWS), readouts=list(READOUTS), anchor=anchor, source_truth_reads=0, target_reads=0,
        optimizer_steps=0, code_commit=rt['code_commit'], elapsed_seconds=time.monotonic() - started))


def frozen_prediction(root, side, commit):
    folder = root / side
    proof = read(folder / 'predictions-frozen.json')
    expected = dict(status='SOURCE_STAGE_PREDICTIONS_FROZEN', dataset=side, source_role='V', count=COUNT[side],
                    views=list(VIEWS), readouts=list(READOUTS), source_truth_reads=0, target_reads=0,
                    optimizer_steps=0, code_commit=commit)
    if any(proof.get(key) != val for key, val in expected.items()) or proof.get('anchor') not in (1, 2):
        raise ValueError('Missing truth-blind source decisions')
    with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, decisions = (data[key] for key in ('ids', 'rx', 'days', 'decisions'))
    if (not validation.valid_ids(ids, COUNT[side]) or rx.shape != ids.shape or days.shape != ids.shape
            or decisions.shape != (len(VIEWS), len(READOUTS), len(ids)) or decisions.dtype.kind != 'i'
            or decisions.min() < 0 or decisions.max() >= validation.CLASSES_PER_SIDE[side]):
        raise ValueError('Incomplete or invalid source stage prediction matrix')
    return ids, rx, days, decisions


def qualifies(summary):
    key_views = ('clean', 'six_scene', 'practical_low_urban')
    overall = summary['overall']
    delta = overall['paired']['full']
    ci = overall['paired_ci95_pp']['full']['six_scene']
    groups = [
        group['paired']['full'][view]['difference_pp']
        for axis in ('by_receiver', 'by_transmitter')
        for group in summary[axis].values() for view in key_views
    ]
    return ci[0] > 0. and min(delta[view]['net'] for view in key_views) >= 0 and min(groups) >= -1.


def score(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Only the independent CPU scorer may read source V truth')
    predictions = {name: frozen_prediction(root, name, rt['code_commit']) for name in GPUS}
    ids, rx, days, decisions = predictions[side]
    truth = validation.source_truth(project, side, ids, rx)
    controls = summarize(decisions, truth, rx, days, READOUTS, draws=2000, seed=SEED)
    eligible = {}
    for name in STRENGTHS:
        values = decisions[:, [READOUTS.index('full'), READOUTS.index(name)]]
        paired = summarize(values, truth, rx, days, ('full', name), draws=2000, seed=SEED)
        eligible[name] = qualifies(paired)
    write(root / side / 'source-scores.json', dict(status='SOURCE_STAGE_SCORED', dataset=side,
          truth_last=True, optimizer_steps=0, target_reads=0, scores=controls, qualifying=eligible))


def dispatch(runtime):
    rt, _, root = runtime_spec(runtime)
    route = validation.route
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    for side in GPUS:
        frozen_prediction(root, side, rt['code_commit'])
    atomic = route.joint.training.write_atomic
    atomic(root / 'state.json', dict(status='SOURCE_STAGE_PREDICTIONS_FROZEN', target_reads=0))
    try:
        for side in GPUS:
            with (root / side / 'score.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime), side],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    except subprocess.SubprocessError:
        atomic(root / 'state.json', dict(status='SOURCE_STAGE_SCORING_FAILED', target_reads=0))
        raise
    scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
    common = [name for name in STRENGTHS if all(row['qualifying'][name] for row in scores.values())]
    winner = max(common, key=lambda name: min(
        -row['scores']['overall']['paired'][name]['six_scene']['difference_pp']
        for row in scores.values()), default=None)
    atomic(root / 'state.json', dict(status='SOURCE_STAGE_SCORED', target_reads=0,
          optimizer_steps=0, truth_last=True, common_candidate=winner))
    print('SOURCE_STAGE_SCORED', winner, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name != 'dispatch':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
