"""Score a matched phase-preservation ablation on native Practical IQ."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_branch_moments_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_branch_moments import BranchMomentFusion
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_phase_preservation import (
    AMPLITUDE_RMS_LIMIT, PHASE_LIMIT, PHASE_RMS_LIMIT, PhasePreservingFusion, polar_counterfactuals,
)
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-phase-preservation-source-s2026122271-r01'
MODULE = 'experiments.pamf_lora_main.unified_phase_preservation_source'
STATUS = 'SOURCE_PRACTICAL_PHASE_PRESERVATION'
PARENT_COMMIT = '3cf7061c914882a3e7324cf60139efde6bc51ca2'
SEED, STEPS, LR, TRUST = 2026122271, 360, .00045, .80
GPUS, FIT_BATCH = previous.GPUS, previous.FIT_BATCH
READOUTS = ('native_phase_held', 'native_phase_bounded')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
slice_frames = previous.slice_frames


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected an immutable Practical phase-preservation run')
    return rt, project, root


@torch.no_grad()
def audit(model, frames, held, teacher, guidance, batch, *, decompose_previous=False):
    _, labels, confidence, _, _ = guidance
    names = ('amplitude_only', 'phase_only', 'complete') if decompose_previous else READOUTS
    outcomes = {mode: dict(repaired=0, harmed=0) for mode in names}
    scales = {mode: [] for mode in names}
    joint_harms_reverted = dict(amplitude_only=0, phase_only=0)
    total, anchor_wrong = 0, 0
    for rows in held.split(batch):
        values = slice_frames(frames[:2], (rows, rows))
        expected = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= TRUST
        anchor_hits = teacher(values.reference).argmax(1) == expected
        total += int(trusted.sum())
        anchor_wrong += int((~anchor_hits & trusted).sum())
        if decompose_previous:
            edited = model(*values)
            waves = (*polar_counterfactuals(values.reference, edited), edited)
        else:
            waves = model.readouts(*values)
        hits = []
        for name, wave in zip(names, waves, strict=True):
            correct = teacher(wave).argmax(1) == expected
            hits.append(correct)
            outcomes[name]['repaired'] += int((correct & ~anchor_hits & trusted).sum())
            outcomes[name]['harmed'] += int((~correct & anchor_hits & trusted).sum())
            scales[name].append((rms(wave - values.reference) / rms(values.reference)).flatten())
        if decompose_previous:
            full_harm = ~hits[-1] & anchor_hits & trusted
            for name, retained in zip(names[:2], hits[:2], strict=True):
                joint_harms_reverted[name] += int((full_harm & retained).sum())
    result = dict(outcomes=outcomes, median_edit_rms={mode: float(torch.cat(parts).median()) for mode, parts in scales.items()},
                  trusted_views=total, trusted_anchor_errors=anchor_wrong)
    if decompose_previous:
        result['complete_harms_reverted'] = joint_harms_reverted
    return result


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root']) / side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    model = PhasePreservingFusion().cuda()
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = FusionInput(*(wave[:stage.BATCH[side]] for wave in frames[0]))
    native = sample.received if side == 'lora' else pair(sample.received)
    expected = sample.reference if side == 'lora' else pair(sample.reference)
    with torch.no_grad():
        output = wrapper(native)
        if output.dtype != native.dtype or output.shape != native.shape:
            raise ValueError('Phase preservation changed the native IQ interface')
        torch.testing.assert_close(output, expected, rtol=1.e-5, atol=1.e-6)
        for wave in model.readouts(*sample):
            torch.testing.assert_close(wave, sample.reference, rtol=0, atol=0)
    print('PHASE_PRESERVATION_NATIVE_SMOKE', side, 'PASS', flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(previous.SEED).permutation(len(labels)).tolist(),
                         dtype=torch.long, device=labels.device)
    held, train = order.split((len(order)//5, len(order) - len(order)//5))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Expected the registered same-packet Clean subset')
    clean_train = (~torch.isin(clean_positions, held)).nonzero().flatten()
    batch = FIT_BATCH[side]

    def objective(rows):
        fit_rows = train[rows]
        clean_rows = clean_train[rows % len(clean_train)]
        sample = slice_frames(frames, (fit_rows, fit_rows, clean_rows))
        held_phase, bounded_phase = model.readouts(*sample)
        count = len(rows)
        reference = sample.reference[:2*count]
        guided = teacher(torch.cat((held_phase[:2*count], bounded_phase[:2*count])))
        guided = guided.unflatten(0, (2, 2, count))
        reference_scores = base[:, fit_rows]
        target, trust = labels[fit_rows], confidence[fit_rows]
        low_urban = low[:, fit_rows]
        recognition = torch.stack([previous.risk.recognition_loss(x, reference_scores, target, trust, low_urban)
                                   for x in guided]).mean()
        amplitude_drift = stage.pre.drift(held_phase[:2*count], reference).unflatten(0, (2, count))
        polar_drift = stage.pre.drift(bounded_phase[:2*count], reference).unflatten(0, (2, count))
        original_correct = reference_scores.argmax(2) == target
        keep = ((amplitude_drift + polar_drift) * original_correct).mean() / .04**2
        clean_reference = sample.reference[-count:]
        clean_drift = stage.pre.drift(held_phase[-count:], clean_reference) + stage.pre.drift(bounded_phase[-count:], clean_reference)
        return recognition + .08 * keep + .25 * clean_drift.mean() / .025**2

    started = time.monotonic()
    route.joint.optimizer.train_steps(model, objective, labels.device, size=len(train), batch=batch, steps=STEPS,
        seed=SEED, lr=LR, label='native-phase-preservation', dataset=side)
    torch.cuda.synchronize()
    optimization_seconds = time.monotonic() - started
    model.eval().requires_grad_(False)
    print('PHASE_PRESERVATION_FIT', side, 'COMPLETE', flush=True)
    prior_folder = Path(rt['project']) / 'runs' / previous.RUN / side
    previous.fit_frozen(prior_folder, side, PARENT_COMMIT)
    prior = BranchMomentFusion().cuda().eval().requires_grad_(False)
    archived = torch.load(prior_folder/'head.pt', map_location='cuda', weights_only=True)
    if archived['proof'] != read(prior_folder/'fit.json'):
        raise ValueError('Expected the frozen prior source-U diagnostic checkpoint')
    prior.load_state_dict(archived['weights'])
    started = time.monotonic()
    old_audit = audit(prior, frames, held, teacher, guidance, batch, decompose_previous=True)
    new_audit = audit(model, frames, held, teacher, guidance, batch)
    torch.cuda.synchronize()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels), train_packets=len(train),
        held_packets=len(held), seed=SEED, split_seed=previous.SEED, steps=STEPS, native_smoke=True,
        amplitude_rms_cap=AMPLITUDE_RMS_LIMIT, phase_rms_cap=PHASE_RMS_LIMIT, phase_radian_cap=PHASE_LIMIT,
        parameters=sum(p.numel() for p in model.parameters()), prior_polar_audit=old_audit, held_candidate=new_audit,
        optimization_seconds=optimization_seconds, audit_seconds=time.monotonic() - started, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder/'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    actual = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        seed=SEED, split_seed=previous.SEED, native_smoke=True, steps=STEPS, real_cache_replay=True)
    if any(actual.get(k) != value for k, value in expected.items()):
        raise ValueError('Expected frozen phase-preservation parameters before opening source V')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native phase preservation')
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
    if read(prior/'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected completed prior same-packet predictions')
    controls = previous.frozen(prior, side, PARENT_COMMIT)
    previous.previous.crossband.predict_cached(rt, project, folder, side, model, teacher, controls, previous.MODES,
        READOUTS, reference_run=previous.RUN, case_log='PHASE_PRESERVATION_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source V truth requires both complete blind matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = ('full', 'moments_correlated', *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(key) for key in row]], truth, rx, days, row, draws=2000, seed=SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
            target_reads=0, comparisons=comparisons, coverage=coverage,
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
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT)
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent phase-preservation scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: s['comparisons'][name]['passes'] for side, s in scores.items()} for name in READOUTS}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('dispatch', 'worker', 'score'):
        command = subcommands.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    options = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[options.pop('operation')](**options)
