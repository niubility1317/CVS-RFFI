"""Fit paired Clean residual moments and score correlated native Practical fusion."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_observable_repair_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_branch_moments import BAND_SIZE, RIDGE, RMS_LIMIT, BranchMomentFusion
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-branch-moments-source-s2026122261-r01'
MODULE = 'experiments.pamf_lora_main.unified_branch_moments_source'
STATUS = 'SOURCE_PRACTICAL_BRANCH_MOMENTS'
PARENT_COMMIT = '7c13208f82a2fca0df4b0d7f3eba3dfa479191ce'
SEED, SHAPE_STEPS, ID_STEPS = 2026122261, 320, 180
STEPS = SHAPE_STEPS + ID_STEPS
GPUS = {'lora': 5, 'wisig': 7}
FIT_BATCH = {'lora': 8, 'wisig': 32}
READOUTS = ('moments_diagonal', 'moments_correlated')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
risk = lag.parent.dual.risk


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected an immutable Practical branch-moment run')
    return rt, project, root


def slice_frames(frames, indices):
    return FusionInput(*(torch.cat([wave[rows] for wave, rows in zip(column, indices, strict=True)])
                         for column in zip(*frames, strict=True)))


def moment_loss(estimated, target):
    return F.smooth_l1_loss(torch.view_as_real(estimated), torch.view_as_real(target), beta=.10)


@torch.no_grad()
def cache_shape_fit(model, practical, control, clean, fit_ids, control_fit, batch):
    features, targets = [], []
    for rows in fit_ids.split(batch):
        sample = slice_frames(practical, (rows, rows))
        context = model.prepare(*sample)
        desired = model.target(context, sample.reference, clean[rows].repeat(2, 1))
        features.append(context.features.unflatten(0, (2, len(rows))).transpose(0, 1))
        targets.append(desired.unflatten(0, (2, len(rows))).transpose(0, 1))
    control_features = [model.prepare(*slice_frames((control,), (rows,))).features for rows in control_fit.split(batch)]
    return torch.cat(features), torch.cat(targets), torch.cat(control_features)


@torch.no_grad()
def audit_holdout(model, frames, clean, held, teacher, guidance, batch):
    base, labels, confidence, _, _ = guidance
    modes = ('anchor', *READOUTS, 'paired_clean_projection')
    errors = {mode: [] for mode in modes}
    repaired = {mode: 0 for mode in modes[1:]}
    harmed = repaired.copy()
    moment_errors = []
    for rows in held.split(batch):
        sample = slice_frames(frames[:2], (rows, rows))
        reference = sample.reference
        context = model.prepare(*sample)
        clean_twice = clean[rows].repeat(2, 1)
        target = model.target(context, reference, clean_twice)
        predicted = model.moments(context.features)
        moment_errors.append((predicted - target).abs().square().flatten(1).mean(1))
        readouts = (model.synthesize(reference, context, predicted, correlated=False),
                    model.synthesize(reference, context, predicted), model.synthesize(reference, context, target))
        desired = context.scale * align_unit(clean_twice, reference / context.scale)
        for mode, output in zip(modes, (reference, *readouts), strict=True):
            errors[mode].append(((output - desired) / context.scale).abs().square().mean(-1))
        expected = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= previous.TRUST
        original = base[:, rows].flatten(0, 1).argmax(-1) == expected
        for mode, output in zip(modes[1:], readouts, strict=True):
            hits = teacher(output).argmax(-1) == expected
            repaired[mode] += int((hits & ~original & trusted).sum())
            harmed[mode] += int((~hits & original & trusted).sum())
    return dict(aligned_mse={mode: float(torch.cat(values).mean()) for mode, values in errors.items()},
                moment_mse=float(torch.cat(moment_errors).mean()), repairs=repaired, harms=harmed)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root']) / side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, *_ = stage.cache.load_fit(rt, side, fit_ids, 'cuda')
    model = BranchMomentFusion().cuda()
    native_model = PracticalDualExchange(fixed, anchor).cuda().eval()
    native_model.fusion = model
    sample = FusionInput(*(wave[:stage.BATCH[side]] for wave in frames[0]))
    native = sample.received if side == 'lora' else pair(sample.received)
    expected = sample.reference if side == 'lora' else pair(sample.reference)
    with torch.no_grad():
        output = native_model(native)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Branch-moment fusion changed the native IQ interface')
        torch.testing.assert_close(output, expected, rtol=1.e-5, atol=1.e-6)
        for wave in model.readouts(*sample):
            torch.testing.assert_close(wave, sample.reference, rtol=0, atol=0)
    print('BRANCH_MOMENTS_NATIVE_SMOKE', side, 'PASS', flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(SEED).permutation(len(clean)).tolist(),
                         dtype=torch.long, device=clean.device)
    held, train = order.split((len(order) // 5, len(order) - len(order) // 5))
    clean_positions = torch.arange(0, len(clean), 5, device=clean.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Unexpected Clean source-U subset ordering')
    train_clean = (~torch.isin(clean_positions, held)).nonzero().flatten()
    batch = FIT_BATCH[side]
    started = time.monotonic()
    train_features, target, clean_features = cache_shape_fit(model, frames[:2], frames[-1], clean, train, train_clean, batch)
    torch.cuda.synchronize()
    shape_cache_seconds = time.monotonic() - started

    def shape_objective(rows):
        observed = train_features[rows].flatten(0, 1)
        keep = clean_features[rows % len(clean_features)]
        moments, identity = model.moments(torch.cat((observed, keep))).split((len(observed), len(keep)))
        return moment_loss(moments, target[rows].flatten(0, 1)) + .35 * identity.abs().square().mean()

    optimize = route.joint.optimizer.train_steps
    started = time.monotonic()
    optimize(model, shape_objective, clean.device, size=len(train), batch=batch, steps=SHAPE_STEPS,
             seed=SEED, lr=.001, label='paired-moments', dataset=side)
    torch.cuda.synchronize()
    shape_seconds = time.monotonic() - started
    del train_features, target, clean_features
    before = audit_holdout(model, frames, clean, held, teacher, guidance, batch)
    print('BRANCH_MOMENTS_SHAPE_FIT', side, 'COMPLETE', flush=True)

    def identity_objective(rows):
        ids = train[rows]
        clean_ids = train_clean[rows % len(train_clean)]
        sample = slice_frames(frames, (ids, ids, clean_ids))
        context = model.prepare(*sample)
        moments = model.moments(context.features)
        restored, retained = model.synthesize(sample.reference, context, moments).split((2 * len(rows), len(rows)))
        observed_scores = teacher(restored).unflatten(0, (2, len(rows)))
        reference_scores = base[:, ids]
        labels_here, confidence_here = labels[ids], confidence[ids]
        recognition = risk.recognition_loss(observed_scores, reference_scores, labels_here, confidence_here, low[:, ids])
        waveform_drift = stage.pre.drift(restored, sample.reference[:-len(rows)]).unflatten(0, (2, len(rows)))
        correct = reference_scores.argmax(-1) == labels_here
        keep = (correct * waveform_drift).mean() / .08**2
        identity = stage.pre.drift(retained, sample.reference[-len(rows):]).mean() / .05**2
        supervision = model.target(context, sample.reference, torch.cat((clean[ids].repeat(2, 1), sample.received[-len(rows):])))
        return recognition + 2. * moment_loss(moments[:-len(rows)], supervision[:-len(rows)]) + .12 * keep + .35 * identity

    started = time.monotonic()
    optimize(model, identity_objective, clean.device, size=len(train), batch=batch, steps=ID_STEPS,
             seed=SEED + 1, lr=.0002, label='keep-and-repair', dataset=side)
    torch.cuda.synchronize()
    identity_seconds = time.monotonic() - started
    model.eval().requires_grad_(False)
    after = audit_holdout(model, frames, clean, held, teacher, guidance, batch)
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(clean), train_packets=len(train),
        held_packets=len(held), seed=SEED, steps=STEPS, shape_steps=SHAPE_STEPS, identity_steps=ID_STEPS,
        band_size=BAND_SIZE, ridge=RIDGE, rms_limit=RMS_LIMIT, native_smoke=True,
        parameters=sum(p.numel() for p in model.parameters()), shape_cache_seconds=shape_cache_seconds,
        shape_seconds=shape_seconds, identity_seconds=identity_seconds, held_after_moments=before,
        held_after_identity=after, **timings)
    with (folder / 'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    actual = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT, seed=SEED,
        native_smoke=True, steps=STEPS, shape_steps=SHAPE_STEPS, identity_steps=ID_STEPS, real_cache_replay=True)
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError('Source V requires branch-moment weights frozen on the registered source U split')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native branch-moment fusion')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected registered source U context cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root / side
    model = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    prior = project / 'runs' / previous.RUN
    if read(prior / 'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected the complete prior same-packet source-V controls')
    controls = previous.frozen(prior, side, PARENT_COMMIT)
    previous.crossband.predict_cached(rt, project, folder, side, model, teacher, controls, previous.MODES,
        READOUTS, reference_run=previous.RUN, case_log='BRANCH_MOMENTS_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source V truth requires both blind prediction matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = ('full', 'observable_continuous', *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(control) for control in row]], truth, rx, days, row,
                               draws=2000, seed=SEED)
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
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent branch-moment scores')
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
