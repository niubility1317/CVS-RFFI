"""Matched Practical source experiment for within-stage gain and physical coupling."""

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_parameter_merge_source as parent
from experiments.pamf_lora_main import unified_practical_merge_replication as replication
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_gain_physical import FusionContext, NativeGainPhysical
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-gain-physical-source-s2026122101-r01'
MODULE = 'experiments.pamf_lora_main.unified_gain_physical_source'
STATUS = 'SOURCE_PRACTICAL_GAIN_PHYSICAL'
GPUS = {'lora': 2, 'wisig': 5}
SEED = 2026122101
ARMS = {'parallel': False, 'coupled': True}
MODES = (*parent.MODES, *ARMS)
stage, read, write, route = parent.stage, parent.read, parent.write, parent.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical gain and physical fusion run')
    return rt, project, root


@torch.no_grad()
def cache_context(model, values, teacher, width):
    frames, logits = [], []
    for raw in values.split(width):
        context, _, valid = model.prepare(raw)
        scores = teacher(context.reference)
        if not bool(valid & torch.isfinite(scores).all()):
            raise FloatingPointError('Invalid native source context or fixed recognition')
        frames.append(context)
        logits.append(scores)
    fields = (torch.cat(values) for values in zip(*frames, strict=True))
    return FusionContext(*fields), torch.cat(logits)


@torch.no_grad()
def smoke(side, raw, fixed, anchor, models, teacher, clean, cached_logits):
    sample = raw[:stage.FIT_BATCH[side]]
    n = len(sample)
    device = sample.device
    actual = teacher(torch.cat((clean[:n], sample)))
    torch.testing.assert_close(actual, torch.cat(tuple(x[:n] for x in cached_logits)), atol=1.e-5, rtol=1.e-5)
    initial = stage.pre.branch_waveform(fixed, sample, anchor)
    native = sample if side == 'lora' else pair(sample)
    expected = initial if side == 'lora' else pair(initial)
    for model in models.values():
        actual = model(native)
        if actual.shape != native.shape or actual.dtype != native.dtype or actual.device != device:
            raise ValueError('Two-stage coupling changed the real native IQ contract')
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print('PRACTICAL_GAIN_PHYSICAL_NATIVE_SMOKE', side, 'PASS', flush=True)


def clean_preservation(scores, frozen):
    labels = frozen.argmax(1)
    before = smooth_margin(frozen, labels).clamp_max(.5)
    return F.softplus(4. * (before - smooth_margin(scores, labels))).mean() / 4.


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    start = time.monotonic()
    device = next(fixed.parameters()).device
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, first, clean_logits, observed_logits = stage.cache.load_fit(rt, side, fit_ids, device)
    models = {name: NativeGainPhysical(fixed, anchor, coupled=coupled).to(device).eval()
              for name, coupled in ARMS.items()}
    prototype = models['parallel']
    models['coupled'].steps.load_state_dict(copy.deepcopy(prototype.steps.state_dict()))
    smoke(side, first, fixed, anchor, models, teacher, clean, (clean_logits, observed_logits))
    raw = route.joint.source_io.packet_arrays(source, fit_ids, side)
    second = stage.pre.partner_observations(raw, fit_ids, side, spawn, practical_partner=stage.risk.PARTNER)
    render_done = time.monotonic()
    count = len(first)
    context, ref = cache_context(prototype, torch.cat((first, second, clean[::5])), teacher, stage.BATCH[side])
    prepared = time.monotonic()
    reference = context.reference[:2*count].unflatten(0, (2, count))
    logits = ref[:2*count].unflatten(0, (2, count))
    labels, confidence = clean_logits.argmax(1), clean_logits.softmax(1).amax(1)
    failed = (logits.argmax(-1) != labels[None]).any(0)
    draw = stage.risk.failure_sampler(np.asarray(failed.cpu().tolist(), dtype=bool))
    low = stage.risk.low_urban_mask(count, device)
    times, conflicts, weights = {}, {}, {}
    for name, model in models.items():
        def loss(rows):
            clean_rows = 2*count + rows % (len(ref) - 2*count)
            selected = torch.cat((rows, count + rows, clean_rows))
            current = FusionContext(*(x[selected] for x in context))
            restored = model.restore(current, current.action())
            n = len(rows)
            scored = teacher(restored)
            scores = scored[:2*n].unflatten(0, (2, n))
            repair, keep = repair_and_group_keep(scores, logits[:, rows], labels[rows], confidence[rows],
                low[:, rows], restored[:2*n].unflatten(0, (2, n)), reference[:, rows],
                restored[2*n:], context.reference[clean_rows])
            return repair, keep + .25 * clean_preservation(scored[2*n:], ref[clean_rows])

        print('PRACTICAL_GAIN_PHYSICAL_TRAIN_ARM', side, name, flush=True)
        started = time.monotonic()
        conflicts[name] = stage.train(model.steps, loss, draw, side=side, arm=name, device=device)
        times[name] = time.monotonic() - started
        model.requires_grad_(False)
        weights[name] = model.steps.state_dict()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                 fit_packets=count, fit_cases=list(stage.VIEWS[1:]), low_urban_views=int(low.sum()),
                 steps=stage.STEPS, architecture=type(prototype).__name__, reference=route.CONTROLS[side],
                 arms=ARMS, seed=SEED, sampler_seed=stage.SEED,
                 backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT,
                 parameters=sum(p.numel() for p in prototype.steps.parameters()),
                 inherited_backbone_parameters=sum(p.numel() for p in fixed.parameters()),
                 stages_per_fusion=2, cg_per_stage=2, preparation_seconds=render_done-start,
                 shared_context_seconds=prepared-render_done, seconds_by_arm=times, conflicts=conflicts,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root']) / side
    with (folder / 'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=weights), stream)
    write(folder / 'fit.json', proof)
    return models


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered two-stage fusion GPU')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = stage.matched.stage.load_anchor(project, side)
    models = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)

    def readouts(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        context, action, valid = models['parallel'].prepare(raw)
        waves = tuple(model.restore(context, action) for model in models.values())
        return (*waves, valid & torch.stack([x.isfinite().all() for x in waves]).all())

    stage.predict_v(rt, project, side, fixed, anchor, models, teacher, modes=MODES,
                    cached_modes=parent.MODES, parent_run=parent.RUN, parent_commit=replication.MERGE_COMMIT,
                    parent_frozen=parent.frozen, native_prediction=readouts)


def frozen(root, side, code):
    proof = read(root / side / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, seed=SEED, source_role='U_s', arms=ARMS,
                    fit_packets=stage.cache.FIT_COUNT, low_urban_views=stage.cache.FIT_COUNT,
                    source_tx_reads=0, source_v_reads=0, target_reads=0, code_commit=code)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('The matched fusion arms are not both frozen')
    return stage.matched.frozen(root, side, code, cases=stage.VIEWS, modes=MODES, steps=stage.STEPS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both native matrices must freeze before CPU source truth')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = stage.matched.validation.source_truth(project, side, ids, rx)
        results = {}
        for arm in ARMS:
            controls = ('full', 'half_strength_merge') if arm == 'parallel' else ('full', 'half_strength_merge', 'parallel')
            modes = (*controls, arm)
            idx = [MODES.index(mode) for mode in modes]
            paired = summarize(prediction[:, idx], truth, rx, days, modes, draws=2000, seed=stage.matched.SEED)
            results[arm] = dict(scores=paired, passes=replication.panel.parent.stage.qualifies(paired))
        cases = stage.matched.report_cases(prediction, truth, errors, modes=MODES, cases=stage.VIEWS)
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side,
              truth_last=True, target_reads=0, arms=results, cases=cases))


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
        reports = {side:read(root / side / 'source-scores.json') for side in GPUS}
        if any(x['status'] != f'{STATUS}_SCORED' or not x['truth_last'] for x in reports.values()):
            raise ValueError('Missing an independent matched fusion source score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name:{side:row['arms'][name]['passes'] for side, row in reports.items()} for name in ARMS}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
