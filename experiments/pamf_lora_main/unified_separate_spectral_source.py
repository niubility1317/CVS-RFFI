"""Fit and score independently bounded point, frame and bin IQ corrections."""

import argparse
from itertools import cycle
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_crossband_direction_source as directions
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_lora_main.unified_practical_stage_tuning import LowUrbanGuard, repair_and_group_keep
from experiments.pamf_lora_main.unified_separate_spectral import CAPS, SeparateSpectralFusion
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-separate-spectral-source-s2026122221-r01'
MODULE = 'experiments.pamf_lora_main.unified_separate_spectral_source'
STATUS = 'SOURCE_PRACTICAL_SEPARATE_SPECTRAL'
PARENT_COMMIT = 'f486f0c49919a7098ad4902c8153bc1193075de3'
SEED, STEPS, LR = 2026122221, 360, .0008
READOUTS = ('separate_no_point', 'separate_three')
MODES = (*directions.MODES, *READOUTS)
GPUS = {'lora': 1, 'wisig': 3}
lag, stage, route, read, write = directions.lag, directions.stage, directions.route, directions.read, directions.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered immutable separate spectral run')
    return rt, project, root


def fit(rt, folder, side, source, ids, spawn, fixed, anchor, teacher):
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    base_logits, labels, confidence, joint_wrong, low = guide
    model = SeparateSpectralFusion().cuda()
    view = frames[0]
    size = stage.BATCH[side]
    sample = tuple(values[:size] for values in view)
    native = sample[0] if side == 'lora' else pair(sample[0])
    expected = sample[1] if side == 'lora' else pair(sample[1])
    wrapped = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapped.fusion = model
    with torch.no_grad():
        actual = wrapped(native)
        torch.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)
        for readout in model.readouts(*sample):
            torch.testing.assert_close(readout, sample[1], rtol=0, atol=0)
        witness = teacher(torch.cat((sample[1], sample[2])))[:size]
        torch.testing.assert_close(witness, base_logits[0, :size], rtol=1.e-5, atol=1.e-5)
    print('SEPARATE_SPECTRAL_SMOKE', side, 'PASS', flush=True)

    guard = LowUrbanGuard(frames[0].received, frames[1].received, torch.stack((frames[0].reference, frames[1].reference)),
                          base_logits, labels, confidence, low, seed=SEED+1)
    sampler = lag.parent.dual.risk.failure_sampler(np.asarray(joint_wrong.any(0).cpu().tolist(), dtype=bool))
    guard_axes = cycle(range(3))

    def objective(rows):
        n = len(rows)
        clean_rows = rows % len(frames[2].reference)
        guard_rows = guard.draw_indices()
        g = len(guard_rows)
        first = low[0, guard_rows, None]
        items = FusionInput(*(torch.cat((a[rows], b[rows], clean[clean_rows],
                                         torch.where(first, a[guard_rows], b[guard_rows])))
                              for a, b, clean in zip(*frames, strict=True)))
        edits = model.corrections(*items)
        restored, clean, protected = model.combine(items.reference, edits).split((2*n, n, g))
        guard_reference = items.reference[-g:]
        isolated = guard_reference + edits[-g:, next(guard_axes)]
        scores, full_guard, axis_guard = teacher(torch.cat((restored, protected, isolated))).split((2*n, g, g))
        pair_scores = scores.unflatten(0, (2, n))
        repair, keep = repair_and_group_keep(pair_scores, base_logits[:, rows], labels[rows],
            confidence[rows], low[:, rows], restored.unflatten(0, (2, n)), items.reference[:2*n].unflatten(0, (2, n)),
            clean, items.reference[2*n:3*n])
        guard_labels, margin = labels[guard_rows], guard.margin[guard_rows]
        full_keep = guard.loss(protected, full_guard, guard_reference, guard_labels, margin)
        axis_keep = guard.loss(isolated, axis_guard, guard_reference, guard_labels, margin)
        consistency = lag.parent.dual.paired_consistency(pair_scores, confidence[rows])
        return repair + keep + .20 * consistency + .50 * full_keep + .35 * axis_keep

    start = time.monotonic()
    route.joint.optimizer.train_steps(model, objective, labels.device, size=len(labels),
        batch=lag.parent.FIT_BATCH[side], steps=STEPS, seed=SEED, lr=LR,
        label='separate-spectral', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        ratios = (rms(model.corrections(*sample)) / rms(sample[1])[:, None]).squeeze(-1)
        rms_ratio = ratios.mean(0).cpu().tolist()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
        steps=STEPS, seed=SEED, caps=list(CAPS), guard_groups=len(guard.pools), native_smoke=True,
        source_smoke_mean_edit_rms=rms_ratio, parameters=sum(p.numel() for p in model.parameters()),
        train_seconds=time.monotonic()-start, **timings)
    with (folder / 'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
                    source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
                    native_smoke=True, steps=STEPS, seed=SEED, caps=list(CAPS), real_cache_replay=True)
    if any(proof.get(k) != value for k, value in expected.items()):
        raise ValueError('Source V replay requires a fully frozen three-axis candidate')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for separate spectral recovery')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Preregistered source U branch cache is required')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root / side
    model = fit(rt, folder, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    previous = project / 'runs' / directions.RUN
    if read(previous / 'state.json')['status'] != f'{directions.STATUS}_SCORED':
        raise ValueError('Expected complete original same-packet directional evidence')
    controls = directions.frozen(previous, side, PARENT_COMMIT)
    directions.crossband.predict_cached(rt, project, folder, side, model, teacher, controls,
        directions.MODES, READOUTS, reference_run=directions.RUN, case_log='SEPARATE_SPECTRAL_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Independent source scorer needs both frozen prediction matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    baseline = ('full', 'fixed_half_dose', 'crossband_additive', 'frame_additive', 'frequency_additive')
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(control) for control in row]], truth, rx, days, row,
                               draws=2000, seed=directions.crossband.EVAL_SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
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
            raise ValueError('Incomplete independent three-axis source scores')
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
