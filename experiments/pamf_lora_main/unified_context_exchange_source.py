"""Separate alternate-branch features from direct waveform transfer on Practical IQ."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_dual_exchange_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import DualExchange, PracticalDualExchange
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq


RUN = '20261202-phase1-unified-practical-context-fusion-source-s2026122051-r01'
MODULE = 'experiments.pamf_lora_main.unified_context_exchange_source'
STATUS = 'SOURCE_PRACTICAL_CONTEXT_EXCHANGE'
PREVIOUS_COMMIT = '094c1859016e49dea0e78ba651760b392f244953'
NEW_MODES = ('old_features_only', 'old_direction_only', 'features_trained')
MODES = (*previous.MODES, *NEW_MODES)
GPUS, BATCH, VIEWS, COUNT = previous.GPUS, previous.BATCH, previous.VIEWS, previous.COUNT
read, write, matched, route = previous.read, previous.write, previous.matched, previous.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered Practical context exchange')
    return rt, project, root


def load_previous_head(root, side, device):
    proof = read(root/side/'fit.json')
    expected = dict(status=f'{previous.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=PREVIOUS_COMMIT,
                    source_role='U_s', steps=previous.STEPS, fit_packets=previous.cache.FIT_COUNT,
                    fit_cases=list(VIEWS[1:]), source_tx_reads=0, source_v_reads=0, target_reads=0, parameters=34124)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected an immutable source-qualified original exchange head')
    payload = torch.load(root/side/'head.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Original exchange head does not match its fit evidence')
    model = DualExchange().to(device)
    model.load_state_dict(payload['weights'], strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict_v(rt, side, project, model, prior, teacher):
    source_root = project/'runs'/previous.RUN
    source_panel = previous.frozen(source_root, side, PREVIOUS_COMMIT)
    ids, rx, days, original_pred, original_errors = source_panel
    observations = matched.provenance.source_observations(project, side, source_panel)

    def load(view):
        native = matched.provenance.native_tensor(matched.validation.load_array(observations, view)).cuda()
        validate_native_iq(native)
        if len(native) != len(ids):
            raise ValueError('Mismatched original Practical source observation count')
        return native

    def predict(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        frame, valid = model.prepare(raw)
        features = prior(*frame, use_direction=False)
        direction = prior(*frame, use_features=False)
        trained = model.fusion(*frame)
        finite = torch.isfinite(features).all() & torch.isfinite(direction).all() & torch.isfinite(trained).all()
        return frame.reference, features, direction, trained, valid & finite

    started = time.monotonic()
    graph = GraphCache(predict, validator=validate_native_iq)
    clean = load('clean')
    if clean.ndim == 3:
        clean = complex_iq(clean)
    new_predictions, new_error = [], []
    for i, view in enumerate(VIEWS):
        native = load(view)
        predicted, errors = [], []
        for start in range(0, len(native), BATCH[side]):
            batch = native[start:start+BATCH[side]]
            reference, *candidates, valid = graph(batch)
            if not bool(valid):
                raise FloatingPointError('Invalid native Practical context output')
            if start == 0:
                logits = teacher(torch.cat((reference, *candidates)))
                baseline, logits = logits[:len(batch)], logits[len(batch):]
                if not bool(baseline.isfinite().all()):
                    raise FloatingPointError('Invalid fixed reference recognition')
                check = np.asarray(baseline.argmax(1).cpu().tolist(), dtype=np.int16)
                if not np.array_equal(check, original_pred[i, previous.MODES.index('full'), :len(check)]):
                    raise ValueError('The same-packet control predictions differ')
            else:
                logits = teacher(torch.cat(candidates))
            if (logits.shape != (len(NEW_MODES)*len(batch), matched.validation.CLASSES_PER_SIDE[side])
                    or not bool(logits.isfinite().all())):
                raise ValueError('Invalid frozen Practical context prediction')
            predicted.append(np.asarray(logits.argmax(1).reshape(len(NEW_MODES), len(batch)).cpu().tolist(),
                                        dtype=np.int16))
            ref = clean[start:start+len(batch)]
            wave_error = torch.stack([matched.waveform_error(wave, ref) for wave in candidates])
            errors.append(np.asarray(wave_error.cpu().tolist(), dtype=np.float32))
        new_predictions.append(np.concatenate(predicted, axis=1))
        new_error.append(np.concatenate(errors, axis=1))
        print('CHANNEL_STRUCTURE_SOURCE_CASE', side, view, len(ids), flush=True)
    output = Path(rt['run_root'])/side
    with (output/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, predictions=np.concatenate((original_pred, np.stack(new_predictions)), 1),
                 waveform=np.concatenate((original_errors, np.stack(new_error)), 1))
    write(output/'predictions-frozen.json', dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
          dataset=side, count=len(ids), source_role='V', cases=list(VIEWS), modes=list(MODES),
          code_commit=rt['code_commit'], reference_run=previous.RUN, reference_commit=PREVIOUS_COMMIT,
          reused=list(previous.MODES), matched_reference_smoke=True, source_truth_reads=0, target_reads=0,
          source_prediction_seconds=time.monotonic()-started))


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for Practical context exchange')
    numerical_policy()
    torch.manual_seed(previous.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    device = torch.device('cuda')
    fixed = route.load_model(project, side, device)
    anchor = matched.stage.load_anchor(project, side)
    model = PracticalDualExchange(fixed, anchor, alternate_direction=False).to(device).eval()
    previous.fit(rt, side, source, ids, spawn, model, anchor, teacher, status=STATUS)
    prior = load_previous_head(project/'runs'/previous.RUN, side, device)
    predict_v(rt, side, project, model, prior, teacher)


def frozen(root, side, commit):
    fit = read(root/side/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', fit_cases=list(VIEWS[1:]), fit_packets=previous.cache.FIT_COUNT,
                    low_urban_views=previous.cache.FIT_COUNT, source_tx_reads=0, parameters=33864)
    if any(fit.get(key) != value for key, value in expected.items()):
        raise ValueError('Missing the frozen Practical feature-only fit')
    return matched.frozen(root, side, commit, modes=MODES, steps=previous.STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires both prediction freezes and an independent CPU scorer')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        metrics = summarize(prediction, truth, rx, days, MODES, draws=2000, seed=matched.SEED)
        ablate = ('without_alternate', 'old_features_only', 'old_direction_only', 'fused')
        controls = {mode:summarize(prediction[:, [MODES.index('full'), MODES.index(mode)]], truth, rx, days,
                                  ('full', mode), draws=2000, seed=matched.SEED)['overall'] for mode in ablate}
        cases = matched.report_cases(prediction, truth, errors, modes=MODES, cases=VIEWS)
        for row in cases.values():
            row['trained_paired'] = row.pop('structured_paired')
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
                                                   target_reads=0, practical=metrics, ablation_vs_full=controls,
                                                   cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        for side in GPUS:
            result = read(root/side/'source-scores.json')
            if result['status'] != f'{STATUS}_SCORED' or not result['truth_last']:
                raise ValueError('Incomplete Practical context evaluation')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
