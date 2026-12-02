"""Evaluate the two directional inputs of a frozen Practical crossband head."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_crossband_spectral_source as crossband
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral import CrossBandSpectralFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-crossband-direction-source-s2026122211-r01'
MODULE = 'experiments.pamf_lora_main.unified_crossband_direction_source'
STATUS = 'SOURCE_PRACTICAL_CROSSBAND_DIRECTION'
PARENT_COMMIT = '93a6466a40f65d2c6e62d07bc92ff794936c9688'
READOUTS = ('frame_additive', 'frequency_additive')
MODES = (*crossband.MODES, *READOUTS)
GPUS = {'lora': 1, 'wisig': 3}
lag, stage, route, read, write = crossband.lag, crossband.stage, crossband.route, crossband.read, crossband.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered immutable crossband direction run')
    return rt, project, root


@torch.no_grad()
def smoke(rt, project, side, head):
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    contract = lag.cache_contract(side, fit_ids, rt['frozen_sources'])
    path = project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt'
    frames, _, _ = lag.load_cache(path, contract, 'cpu')
    raw = frames[0].received[:1].cuda()
    native = raw if side == 'lora' else pair(raw)
    validate_native_iq(native)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    wrapped = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapped.fusion = head
    reference, other, valid = wrapped.native_references(native)
    point, complete = head.readouts(raw, reference, other)
    actual = wrapped(native)
    expected = complete if side == 'lora' else pair(complete)
    torch.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)
    directed = head.directional_readouts(raw, reference, other)
    if (not bool(valid) or any(x.shape != raw.shape or x.dtype != raw.dtype or not bool(x.isfinite().all())
                               for x in (point, complete, *directed))):
        raise ValueError('Directional inference altered the native source contract')
    print('CROSSBAND_DIRECTION_SMOKE', side, 'PASS', flush=True)


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_LOCKED', dataset=side, code_commit=code, source_role='U_s',
                    parent_run=crossband.RUN, parent_commit=PARENT_COMMIT, steps=0,
                    source_tx_reads=0, source_v_reads=0, target_reads=0, native_smoke=True)
    if any(proof.get(k) != value for k, value in expected.items()):
        raise ValueError('Only locked same-checkpoint ablations can replay source V')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected directional ablation GPU')
    numerical_policy()
    previous = project / 'runs' / crossband.RUN
    if read(previous / 'state.json')['status'] != f'{crossband.STATUS}_SCORED':
        raise ValueError('Expected the completed original source-only checkpoint')
    crossband.fit_frozen(previous / side, side, PARENT_COMMIT)
    checkpoint = torch.load(previous / side / 'head.pt', map_location='cpu', weights_only=True)
    if checkpoint['proof'] != read(previous / side / 'fit.json'):
        raise ValueError('Directional ablation checkpoint differs from the original fit')
    head = CrossBandSpectralFusion()
    head.load_state_dict(checkpoint['weights'], strict=True)
    head = head.cuda().eval().requires_grad_(False)
    smoke(rt, project, side, head)
    folder = root / side
    write(folder / 'fit.json', dict(status=f'{STATUS}_LOCKED', dataset=side, code_commit=rt['code_commit'],
          source_role='U_s', parent_run=crossband.RUN, parent_commit=PARENT_COMMIT, steps=0, source_tx_reads=0,
          source_v_reads=0, target_reads=0, native_smoke=True))
    fit_frozen(folder, side, rt['code_commit'])
    originals = crossband.frozen(previous, side, PARENT_COMMIT)
    teacher = route.joint.source_teacher(rt, side)
    readouts = SimpleNamespace(readouts=head.directional_readouts)
    crossband.predict_cached(rt, project, folder, side, readouts, teacher, originals,
                             crossband.MODES, READOUTS, reference_run=crossband.RUN,
                             case_log='CROSSBAND_DIRECTION_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def interaction(point, full, frame, frequency):
    """Changes unique to the joined nonlinear path, relative to the pointwise readout."""
    return dict(only_full_repairs=int((~point & full & ~frame & ~frequency).sum()),
                only_full_harms=int((point & ~full & frame & frequency).sum()))


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source V truth scoring needs both finished blind matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        point, joint, time, freq = (
            hits[:, MODES.index(name)] for name in ('pointwise_additive', 'crossband_additive', *READOUTS))
        comparisons, coverage = {}, {}
        baseline = ('full', 'fixed_half_dose', 'pointwise_additive', 'crossband_additive')
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(x) for x in row]], truth, rx, days, row,
                               draws=2000, seed=crossband.EVAL_SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
        groups = dict(by_receiver={str(k): rx == k for k in np.unique(rx)},
                      by_transmitter={str(k): truth == k for k in np.unique(truth)})
        directions = (point, joint, time, freq)
        paired_interaction = {name: interaction(*(values[i] for values in directions))
                              for i, name in enumerate(stage.VIEWS)}
        lower_city_groups = {group: {k: interaction(*(values[-1, mask] for values in directions))
                                    for k, mask in masks.items()} for group, masks in groups.items()}
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, coverage=coverage, interaction=paired_interaction,
              low_urban_interaction_groups=lower_city_groups,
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
            raise ValueError('Incomplete independent directional scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: s['comparisons'][name]['passes'] for side, s in scores.items()} for name in READOUTS}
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
