"""Fit and score a local detail gate while preserving the existing amplitude proposal."""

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
from experiments.pamf_lora_main import unified_envelope_preservation_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_envelope_preservation import DETAIL_SHARE
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler, recognition_loss
from experiments.pamf_lora_main.unified_local_detail import DetailContext, LocalDetailFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-local-detail-source-s2026122291-r01'
MODULE = 'experiments.pamf_lora_main.unified_local_detail_source'
STATUS = 'SOURCE_PRACTICAL_LOCAL_DETAIL'
PARENT_COMMIT = '5eb5be541f3c95641348f486b4e798ba9afd81df'
SEED, STEPS, LR = 2026122291, 300, .00045
SPLIT_SEED, FIT_BATCH, TRUST = previous.SPLIT_SEED, previous.FIT_BATCH, previous.TRUST
GPUS = {'lora': 5, 'wisig': 1}
READOUTS = ('packet_detail_gate', 'local_detail_gate')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable local-detail run')
    return rt, project, root


@torch.no_grad()
def contexts(model, frames, batch):
    result = []
    for frame in frames:
        parts = [model.prepare(*values) for values in zip(*(wave.split(batch) for wave in frame), strict=True)]
        result.append(DetailContext(*(torch.cat(parts) for parts in zip(*parts, strict=True))))
    return tuple(result)


def select_context(frames, rows):
    return DetailContext(*(torch.cat([field[idx] for field, idx in zip(chunk, rows, strict=True)])
                           for chunk in zip(*frames, strict=True)))


@torch.no_grad()
def observe_detail_effect(model, frames, train, teacher, labels, confidence, batch):
    groups = []
    for rows in train.split(batch):
        value = select_context(frames[:2], (rows, rows))
        expected = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= TRUST
        result = [teacher(model.apply(value, dose)).argmax(1) == expected for dose in (0., 1.)]
        groups.append(((result[1].int() - result[0].int()) * trusted).unflatten(0, (2, len(rows))))
    return torch.cat(groups, 1)


@torch.no_grad()
def audit(model, frames, held, teacher, labels, confidence, batch):
    names = ('slow', 'quarter', 'all_detail', *READOUTS)
    repairs, harms = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
    means, spread = [], []
    reference_errors, trusted_count = 0, 0
    for rows in held.split(batch):
        value = select_context(frames[:2], (rows, rows))
        desired, trusted = labels[rows].repeat(2), confidence[rows].repeat(2) >= TRUST
        local, average = model.strengths(value)
        base = teacher(value.reference).argmax(1) == desired
        reference_errors += int((~base & trusted).sum())
        trusted_count += int(trusted.sum())
        for name, dose in zip(names, (0., DETAIL_SHARE, 1., average, local), strict=True):
            hit = teacher(model.apply(value, dose)).argmax(1) == desired
            repairs[name] += int((hit & ~base & trusted).sum())
            harms[name] += int((~hit & base & trusted).sum())
        means.append(average.flatten())
        spread.append(local.std(unbiased=False, dim=1))
    return dict(repaired=repairs, harmed=harms, median_packet_dose=float(torch.cat(means).median()),
                median_within_packet_dose_std=float(torch.cat(spread).median()),
                trusted_reference_errors=reference_errors, trusted_views=trusted_count)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root'])/side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    prior = Path(rt['project'])/'runs'/previous.RUN/side
    previous.fit_frozen(prior, side, PARENT_COMMIT)
    parent = torch.load(prior/'head.pt', map_location='cuda', weights_only=True)
    if parent['proof'] != read(prior/'fit.json') or parent['proof']['split_seed'] != SPLIT_SEED:
        raise ValueError('Expected the envelope parent from the same legal source U split')
    model = LocalDetailFusion().cuda()
    model.envelope.load_state_dict(parent['weights'])
    model.envelope.eval()

    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = FusionInput(*(x[:stage.BATCH[side]] for x in frames[0]))
    native = sample.received if side == 'lora' else pair(sample.received)
    with torch.no_grad():
        expected = model.envelope.readouts(*sample)[1]
        for output in model.readouts(*sample):
            torch.testing.assert_close(output, expected, rtol=1.e-5, atol=1.e-6)
        actual = wrapper(native)
        if actual.shape != native.shape or actual.dtype != native.dtype:
            raise ValueError('Local detail gate changed the native IQ format')
        torch.testing.assert_close(actual, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
    print('LOCAL_DETAIL_NATIVE_SMOKE', side, 'PASS', flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(SPLIT_SEED).permutation(len(labels)).tolist(),
                         dtype=torch.long, device=labels.device)
    outside = len(order)//5
    held, train = order.split((outside, len(order) - outside))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Expected the original Clean subset and physical row order')
    train_clean = (~torch.isin(clean_positions, held)).nonzero().flatten()
    batch = FIT_BATCH[side]
    started = time.monotonic()
    cache = contexts(model, frames, batch)
    use_detail = observe_detail_effect(model, cache, train, teacher, labels, confidence, batch)
    torch.cuda.synchronize()
    precompute = time.monotonic() - started
    sampler = failure_sampler(np.asarray(use_detail.ne(0).any(0).cpu().tolist(), dtype=bool))

    def objective(rows):
        idx = train[rows]
        clean_idx = train_clean[rows % len(train_clean)]
        sample = select_context(cache, (idx, idx, clean_idx))
        count = len(rows)
        local, average = model.strengths(sample)
        repaired, control = model.apply(sample, local).split((2*count, count))
        guided = teacher(repaired).unflatten(0, (2, count))
        reference, target, trust, low_urban = base[:, idx], labels[idx], confidence[idx], low[:, idx]
        identity = recognition_loss(guided, reference, target, trust, low_urban)
        retain = previous.keep_margin(guided[None], reference, target, trust, low_urban)
        observed = use_detail[:, rows]
        dose = average[:2*count].reshape(2, count).clamp(1.e-5, 1. - 1.e-5)
        preference = F.binary_cross_entropy(dose, (observed > 0).float(), reduction='none')
        changed = observed != 0
        conditional = (preference * changed).sum() / changed.sum().clamp_min(1)
        clean = stage.pre.drift(control, sample.reference[-count:]).mean()
        return identity + .12 * retain + .10 * conditional + .25 * clean / .025**2

    started = time.monotonic()
    route.joint.optimizer.train_steps(model.gate, objective, labels.device, size=len(train), batch=batch, steps=STEPS,
        seed=SEED, lr=LR, label='native-local-detail', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    train_seconds = time.monotonic() - started
    model.eval().requires_grad_(False)
    print('LOCAL_DETAIL_FIT', side, 'COMPLETE', flush=True)
    started = time.monotonic()
    held_result = audit(model, cache, held, teacher, labels, confidence, batch)
    torch.cuda.synchronize()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels), train_packets=len(train),
        held_packets=len(held), seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, native_smoke=True,
        parent_code=PARENT_COMMIT, proposal_frozen=True, trainable_gate_parameters=sum(p.numel() for p in model.gate.parameters()),
        helped_full_detail=int((use_detail > 0).sum()), harmed_full_detail=int((use_detail < 0).sum()),
        holdout_audit=held_result, precompute_seconds=precompute, optimization_seconds=train_seconds,
        audit_seconds=time.monotonic() - started, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder/'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    actual = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        parent_code=PARENT_COMMIT, seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, proposal_frozen=True,
        native_smoke=True, real_cache_replay=True)
    if any(actual.get(k) != value for k, value in expected.items()):
        raise ValueError('Source V requires the frozen local gate and its source-only proposal')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for local-detail preservation')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected registered source U context cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, teacher = route.load_model(project, side, 'cuda'), route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root/side
    model = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    prior = project/'runs'/previous.RUN
    if read(prior/'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected complete source V controls')
    controls = previous.frozen(prior, side, PARENT_COMMIT)
    predict_cached(rt, project, folder, side, model, teacher, controls, previous.MODES,
        READOUTS, reference_run=previous.RUN, case_log='LOCAL_DETAIL_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root/side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source V truth requires both complete blind matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full','other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = ('full','slow_plus_quarter_detail',*READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(key) for key in row]], truth, rx, days, row, draws=2000, seed=SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True, target_reads=0,
            comparisons=comparisons, coverage=coverage,
            cases=stage.matched.report_cases(pred, truth, errors, modes=MODES, cases=stage.VIEWS)))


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
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent local-detail scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: s['comparisons'][name]['passes'] for side, s in scores.items()} for name in READOUTS}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('dispatch','worker','score'):
        command = commands.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    options = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[options.pop('operation')](**options)
