"""Fit additive cross-bin and cross-frame edits on the authorized Practical source U."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_spectral_dose_source as dose
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral import CrossBandSpectralFusion


RUN = '20261202-phase1-unified-practical-crossband-spectral-source-s2026122201-r01'
MODULE = 'experiments.pamf_lora_main.unified_crossband_spectral_source'
STATUS = 'SOURCE_PRACTICAL_CROSSBAND_SPECTRAL'
DOSE_COMMIT = '561281c9a484716ccbef91c827e676414ec0607b'
READOUTS = ('pointwise_additive', 'crossband_additive')
MODES = (*dose.MODES, *READOUTS)
EVAL_SEED = 2026122201
GPUS = {'lora': 0, 'wisig': 2}
overlap, lag, stage, route, read, write = dose.parent, dose.lag, dose.stage, dose.route, dose.read, dose.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered immutable crossband source run')
    return rt, project, root


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
                    fit_packets=stage.cache.FIT_COUNT, steps=lag.parent.STEPS, seed=lag.parent.SEED,
                    inputs_reloaded_from_cache=True, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(k) != value for k, value in expected.items()):
        raise ValueError('Crossband weights must be frozen before loading the source V panel')


@torch.no_grad()
def predict(rt, project, root, side, head, teacher):
    folder = root / side
    fit_frozen(folder, side, rt['code_commit'])
    previous = dose.frozen(project / 'runs' / dose.RUN, side, DOSE_COMMIT)
    predict_cached(rt, project, folder, side, head, teacher, previous, dose.MODES, READOUTS,
                   reference_run=dose.RUN, case_log='CROSSBAND_SOURCE_CASE')


@torch.no_grad()
def predict_cached(rt, project, folder, side, head, teacher, previous, reused, readouts, *, reference_run, case_log):
    ids, rx, days, prior, prior_errors = previous
    context = project / 'runs' / overlap.RUN / side / 'source-v-branches'
    contract = overlap.v_contract(rt, side, ids)
    index = read(context / 'index.json')
    if (index['status'] != 'V_BRANCHES_FROZEN' or index['contract'] != contract or index['cases'] != list(stage.VIEWS)
            or index['replayed_decisions'] != 2 * len(ids) * len(stage.VIEWS)):
        raise ValueError('Source V cache is incompatible with the archived prediction rows')
    decisions, errors = [], []
    started, loading = time.monotonic(), 0.
    for i, scene in enumerate(stage.VIEWS):
        t0 = time.monotonic()
        values = overlap.load_scene(context / f'{scene}.pt', contract, scene, 'cuda')
        torch.cuda.synchronize()
        loading += time.monotonic() - t0
        if scene == 'clean':
            clean = values.received
        pred, error, witness = overlap.decide(side, values, head, teacher, clean)
        if pred.shape != (len(readouts), len(ids)) or error.shape != pred.shape:
            raise ValueError('Source-V candidate readouts differ from the registered matrix')
        if not np.array_equal(witness, prior[i, reused.index('full'), :len(witness)]):
            raise ValueError('Real frozen anchor prediction differs from the source-V archive')
        decisions.append(pred)
        errors.append(error)
        print(case_log, side, scene, len(ids), flush=True)
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, predictions=np.concatenate((prior, np.stack(decisions)), 1),
                 waveform=np.concatenate((prior_errors, np.stack(errors)), 1))
    write(folder / 'predictions-frozen.json', dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
          dataset=side, count=len(ids), source_role='V', cases=list(stage.VIEWS), modes=[*reused, *readouts],
          code_commit=rt['code_commit'], source_truth_reads=0, target_reads=0, reused=list(reused),
          reference_run=reference_run, source_prediction_seconds=time.monotonic()-started, load_seconds=loading))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered worker GPU')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected the already registered source U cache for this comparison')
    numerical_policy()
    torch.manual_seed(lag.parent.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    fit = lag.fit(rt, side, source, ids, spawn, fixed, anchor, teacher, make_head=CrossBandSpectralFusion,
                  fit_status=STATUS, label='crossband-spectral')
    predict(rt, project, root, side, fit.fusion, teacher)


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=lag.parent.STEPS, cases=stage.VIEWS,
                                count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Independent CPU scoring requires both complete blind predictions')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        original, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        baseline = ('full', 'lag_filter', 'overlap_complex', 'fixed_half_dose')
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            cols = [MODES.index(mode) for mode in row]
            result = summarize(pred[:, cols], truth, rx, days, row, draws=2000, seed=EVAL_SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(original, alternate, hits[:, MODES.index(name)][:, None])
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, coverage=coverage,
              cases=stage.matched.report_cases(pred, truth, errors, modes=MODES, cases=stage.VIEWS)))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent crossband scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: score['comparisons'][name]['passes'] for side, score in scores.items()} for name in READOUTS}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    options = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[options.pop('operation')](**options)
