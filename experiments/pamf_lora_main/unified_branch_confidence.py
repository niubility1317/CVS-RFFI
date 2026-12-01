"""Measure confidence on disagreements of the frozen native recovery paths."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.pamf_lora_main import unified_inherited_v_truth as source
from experiments.pamf_lora_main.unified_anchored_spectral_probe import load_anchor


RUN = '20261201-phase1-unified-branch-confidence-s2026120231-r01'
MODULE = 'experiments.pamf_lora_main.unified_branch_confidence'
PREDICTION_COMMIT = '9f8455cbdd7e23f9a37220a94b28c4dd90112733'
THRESHOLDS = (0., .05, .15, .30)
GPUS, VIEWS, BRANCHES = source.GPUS, source.VIEWS, source.BRANCHES
read, write = source.read, source.write


def runtime_spec(path):
    rt = read(path)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable confidence diagnostic')
    prior = project / 'runs' / source.RUN
    state = read(prior / 'state.json')
    if state.get('status') != 'SOURCE_V_DIAGNOSTIC_SCORED' or not state.get('truth_last') or state.get('target_reads') != 0:
        raise ValueError('Expected the completed source V panel')
    return rt, project, root, prior


def disagreement(decisions, anchor):
    return np.flatnonzero(np.any(decisions != decisions[anchor], axis=0))


@torch.no_grad()
def native_logits(model, teacher, raw, side):
    _, local, posterior, _ = source.route.parent.checked_forward(model, raw, side)
    logits = teacher(torch.cat((raw, local, posterior)))
    shape = len(BRANCHES), len(raw), source.CLASSES_PER_SIDE[side]
    if logits.shape != (shape[0] * shape[1], shape[2]) or logits.dtype != torch.float32 or not bool(logits.isfinite().all()):
        raise ValueError('Expected finite same-reader logits for the three native waveforms')
    return logits.reshape(shape)


def view_logits(model, teacher, values, side, indices):
    if not len(indices):
        return np.empty((len(BRANCHES), 0, source.CLASSES_PER_SIDE[side]), np.float32)
    batch = source.BATCH[side]
    chunks = []
    for offset in range(0, len(indices), batch):
        raw = source.as_complex(values[indices[offset:offset+batch]])
        logits = native_logits(model, teacher, raw, side)
        chunks.append(np.asarray(logits.cpu().tolist(), dtype=np.float32))
    return np.concatenate(chunks, axis=1)


def worker(runtime, side):
    rt, project, root, prior = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered physical GPU')
    source.numerical_policy()
    u, u_ids, spawn = source.route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = source.route.joint.source_teacher(rt, side)
    model = source.route.load_model(project, side, torch.device('cuda'))
    joint = source.route.joint
    sample = joint.source_io.unit_iq(joint.source_io.packet_arrays(u, np.asarray(u_ids)[:2], side))
    with torch.no_grad():
        expected, _ = source.readouts(model, teacher, sample, side, verify=True)
        torch.testing.assert_close(native_logits(model, teacher, sample, side).argmax(dim=2), expected[:3], rtol=0, atol=0)
    print('UNIFIED_CONFIDENCE_NATIVE_SMOKE', side, 'PASS', flush=True)
    started = time.monotonic()
    ids, rx, days, original, _ = source.frozen_prediction(prior, side, PREDICTION_COMMIT, arrays=True)
    anchor = load_anchor(project, side)
    if side == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as reference

        lora = source.lora_source(project)
        contract = reference.source_contract(lora)
        rows, rx_indices, panel_ids = reference.panel(lora, contract)
        receiver = np.asarray(source.SOURCE)[rx_indices]
        if not np.array_equal(ids, panel_ids) or not np.array_equal(rx, receiver):
            raise ValueError('LoRa IQ order changed from the frozen source V predictions')
        iq = reference.native(lora, 'V', contract['counts']['V'])[rows]
        jobs = [(int(i), r, x) for i, r, x in zip(rows, receiver, iq, strict=True)]
        views = source.lora_views(reference, jobs, spawn, lambda values: values)
    else:
        _, cache = source.wisig_config(project)
        if (not np.array_equal(ids, source.load_array(cache, 'physical_ids'))
                or not np.array_equal(rx, source.load_array(cache, 'rx'))
                or not np.array_equal(days, source.load_array(cache, 'day'))
                or not np.all(source.load_array(cache, 'roles') == 'V')):
            raise ValueError('WiSig IQ order or role changed from the frozen source V predictions')
        views = ((scene, source.load_array(cache, scene)) for scene in VIEWS)
    predictions = {}
    for view, values in views:
        actual = original[VIEWS.index(view), :3]
        selected = disagreement(actual, anchor)
        logits = view_logits(model, teacher, values, side, selected)
        if not np.array_equal(logits.argmax(axis=2), actual[:, selected]):
            raise ValueError(f'Teacher top-1 replay differs from frozen endpoint predictions: {side}/{view}')
        predictions[view] = logits
        print('UNIFIED_CONFIDENCE_VIEW_FROZEN', side, view, len(selected), flush=True)
    with (root / side / 'logits.npz').open('xb') as stream:
        np.savez(stream, **predictions)
    write(root / side / 'logits-frozen.json', dict(
        status='SOURCE_V_CONFIDENCE_FROZEN', dataset=side, code_commit=rt['code_commit'], original_prediction=source.RUN,
        anchor=anchor, views={view: values.shape[1] for view, values in predictions.items()},
        source_truth_reads=0, target_reads=0, optimizer_steps=0, seconds=time.monotonic()-started))


def frozen_side(rt, project, root, prior, side):
    mark = read(root / side / 'logits-frozen.json')
    anchor = load_anchor(project, side)
    expected = dict(status='SOURCE_V_CONFIDENCE_FROZEN', dataset=side, code_commit=rt['code_commit'],
                    original_prediction=source.RUN, anchor=anchor, source_truth_reads=0, target_reads=0, optimizer_steps=0)
    if any(mark.get(key) != value for key, value in expected.items()) or set(mark['views']) != set(VIEWS):
        raise ValueError('Expected both frozen source V confidence rows before truth')
    ids, rx, _, original, _ = source.frozen_prediction(prior, side, PREDICTION_COMMIT, arrays=True)
    with np.load(root / side / 'logits.npz', allow_pickle=False) as saved:
        packet_logits = {view: saved[view] for view in VIEWS}
    for view, decisions in zip(VIEWS, original[:, :3], strict=True):
        selected = disagreement(decisions, anchor)
        logits = packet_logits[view]
        if (mark['views'][view] != len(selected) or logits.shape != (3, len(selected), source.CLASSES_PER_SIDE[side])
                or logits.dtype != np.float32 or not np.isfinite(logits).all()
                or not np.array_equal(logits.argmax(axis=2), decisions[:, selected])):
            raise ValueError(f'Invalid frozen per-packet confidence replay: {side}/{view}')
    return ids, rx, original[:, :3], packet_logits, anchor


def evidence(logits, decisions, anchor, backup):
    # Softmax outputs are scores from the same frozen head for all three branches.
    stable = np.exp(logits.astype(np.float64) - logits.max(axis=2, keepdims=True))
    probs = stable / stable.sum(axis=2, keepdims=True)
    rows = np.arange(logits.shape[1])
    a, b = decisions[anchor], decisions[backup]
    self_score = probs[backup, rows, b] - probs[anchor, rows, a]
    cross_score = .5 * (probs[backup, rows, b] - probs[backup, rows, a]
                        + probs[anchor, rows, b] - probs[anchor, rows, a])
    return np.stack((self_score, cross_score))


SCORES = ('own_top_score', 'two_branch_class_support')


def discrimination(score, repair, harm):
    bad = np.sort(score[harm])
    good = score[repair]
    if not len(good) or not len(bad):
        return dict(repaired=len(good), harmed=len(bad), auc=None)
    wins = np.searchsorted(bad, good, side='left') + np.searchsorted(bad, good, side='right')
    return dict(repaired=len(good), harmed=len(bad), auc=float(wins.sum()/(2*len(good)*len(bad))))


def evaluate(original, packet_logits, labels, rx, anchor):
    # A tie or insufficient evidence keeps the source-selected branch. Both wrong is counted as a switch and zero gain.
    branches = (0, 3-anchor)
    values = {}
    for view, decisions in zip(VIEWS, original, strict=True):
        indices = disagreement(decisions, anchor)
        choice = decisions[:, indices]
        scores = np.stack([evidence(packet_logits[view], choice, anchor, other) for other in branches], axis=1)
        hit = choice == labels[indices][None, :]
        possible = choice[list(branches)] != choice[anchor]
        reference = hit[anchor]
        alternatives = hit[list(branches)]
        values[view] = dict(scores=scores, reference=reference, alternatives=alternatives,
                            possible=possible, groups=rx[indices], decisions=choice)
    result = {}
    scopes = {view: (view,) for view in VIEWS}
    scopes['six_practical'] = VIEWS[1:]
    for scope, view_names in scopes.items():
        keys = ('scores', 'reference', 'alternatives', 'possible', 'groups', 'decisions')
        scores, reference, alternatives, possible, groups, decisions = (
            np.concatenate([values[view][key] for view in view_names], axis=-1) for key in keys)
        row = dict(disagreements=len(reference), diagnostics={}, policies={})
        for index, name in enumerate(SCORES):
            scored = scores[index]
            repairs = alternatives & ~reference
            harms = ~alternatives & reference
            row['diagnostics'][name] = {BRANCHES[branch]: discrimination(scores_i, fixes, losses)
                                        for branch, scores_i, fixes, losses in zip(branches, scored, repairs, harms, strict=True)}
            eligible = np.where(possible, scored, -np.inf)
            pick = eligible.argmax(axis=0)
            selected = eligible[pick, np.arange(len(reference))]
            utility = alternatives[pick, np.arange(len(reference))].astype(np.int8) - reference.astype(np.int8)
            for threshold in THRESHOLDS:
                switched = selected > threshold
                change = utility * switched
                received = {str(group): int(change[groups == group].sum()) for group in np.unique(rx)}
                row['policies'][f'{name}/{threshold:.2f}'] = dict(switches=int(switched.sum()),
                       repaired=int((change == 1).sum()), harmed=int((change == -1).sum()),
                       net=int(change.sum()), net_by_source_receiver=received)
        row['two_alternatives_agree'] = dict(
            repaired=int((possible.all(axis=0) & (decisions[branches[0]] == decisions[branches[1]])
                          & alternatives[0] & ~reference).sum()),
            harmed=int((possible.all(axis=0) & (decisions[branches[0]] == decisions[branches[1]])
                         & ~alternatives[0] & reference).sum()))
        result[scope] = row
    return result


def score(runtime):
    rt, project, root, prior = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Only the independent CPU scorer may open source V truth')
    frozen = {side: frozen_side(rt, project, root, prior, side) for side in GPUS}
    for side, (ids, rx, decisions, logits, anchor) in frozen.items():
        labels = source.source_truth(project, side, ids, rx)
        evaluated = evaluate(decisions, logits, labels, rx, anchor)
        write(root / side / 'confidence-scores.json', dict(
            status='SOURCE_V_CONFIDENCE_SCORED', count=len(ids), dataset=side, anchor=BRANCHES[anchor],
            truth_last=True, target_reads=0, optimizer_steps=0, views=evaluated))


def dispatch(runtime):
    rt, project, root, prior = runtime_spec(runtime)
    window = source.route.joint.window_screen
    window.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    for side in GPUS:
        frozen_side(rt, project, root, prior, side)
    state = root / 'state.json'
    atomic = source.route.joint.training.write_atomic
    atomic(state, dict(status='SOURCE_V_CONFIDENCE_FROZEN', source_truth_reads=0, target_reads=0))
    try:
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
    except (OSError, subprocess.SubprocessError):
        atomic(state, dict(status='SOURCE_V_CONFIDENCE_SCORING_FAILED', target_reads=0))
        raise
    atomic(state, dict(status='SOURCE_V_CONFIDENCE_COMPLETE', truth_last=True, target_reads=0, optimizer_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
