"""Train a shared phase-preserving amplitude-envelope correction on source U."""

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
from experiments.pamf_lora_main import unified_phase_preservation_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_branch_moments_source import SEED as SPLIT_SEED
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_envelope_preservation import DETAIL_SHARE, EnvelopePreservingFusion, split_amplitude_edit
from experiments.pamf_lora_main.unified_hard_pair_curriculum import recognition_loss
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_phase_preservation import PhasePreservingFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-envelope-preservation-source-s2026122281-r01'
MODULE = 'experiments.pamf_lora_main.unified_envelope_preservation_source'
STATUS = 'SOURCE_PRACTICAL_ENVELOPE_PRESERVATION'
PARENT_COMMIT = '2cbce87890571bb66764dd8ffbdbabefccbdc154'
SEED, STEPS, LR = 2026122281, 260, .00018
MARGIN_CAP = .25
GPUS = {'lora': 5, 'wisig': 1}
FIT_BATCH, TRUST = previous.FIT_BATCH, previous.TRUST
READOUTS = ('slow_amplitude', 'slow_plus_quarter_detail')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
slice_frames = previous.slice_frames


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable amplitude-envelope run')
    return rt, project, root


def decision_margin(scores, labels):
    chosen = labels.expand(scores.shape[:-1]).unsqueeze(-1)
    winner = scores.gather(-1, chosen).squeeze(-1)
    mask = F.one_hot(labels, scores.shape[-1]).bool()
    return winner - scores.masked_fill(mask, -torch.inf).amax(-1)


def keep_margin(scores, reference, labels, confidence, low_urban):
    before = decision_margin(reference, labels)
    valid = (before > 0.) & (confidence >= TRUST)
    required = before.clamp(0., MARGIN_CAP)
    gap = (required - decision_margin(scores, labels)).relu() / MARGIN_CAP
    weight = valid * (1. + .5 * low_urban)
    return (gap.square() * weight).sum() / (scores.shape[0] * weight.sum()).clamp_min(1.)


@torch.no_grad()
def audit(prior, model, frames, held, teacher, guidance, batch):
    _, labels, confidence, _, _ = guidance
    modes = ('previous_full', 'previous_slow', 'previous_detail', *READOUTS)
    repaired = dict.fromkeys(modes, 0)
    harmed = repaired.copy()
    reverted = dict.fromkeys(modes[1:], 0)
    magnitudes = {name: [] for name in modes}
    total, anchor_errors = 0, 0
    for rows in held.split(batch):
        sample = slice_frames(frames[:2], (rows, rows))
        reference = sample.reference
        label, trusted = labels[rows].repeat(2), confidence[rows].repeat(2) >= TRUST
        anchor_hit = teacher(reference).argmax(1) == label
        previous_full = prior(*sample)
        smooth, detail = split_amplitude_edit(reference, previous_full - reference, model.window)
        outputs = (previous_full, reference + smooth, reference + detail, *model.readouts(*sample))
        old_hit = teacher(previous_full).argmax(1) == label
        prior_harm = (~old_hit & anchor_hit) & trusted
        total += int(trusted.sum())
        anchor_errors += int((~anchor_hit & trusted).sum())
        for mode, wave in zip(modes, outputs, strict=True):
            hit = old_hit if mode == 'previous_full' else teacher(wave).argmax(1) == label
            repaired[mode] += int((hit & ~anchor_hit & trusted).sum())
            harmed[mode] += int((~hit & anchor_hit & trusted).sum())
            if mode != 'previous_full':
                reverted[mode] += int((hit & prior_harm).sum())
            magnitudes[mode].append((rms(wave - reference)/rms(reference)).flatten())
    return dict(repaired=repaired, harmed=harmed, prior_harms_reverted=reverted,
                median_edit_rms={name: float(torch.cat(parts).median()) for name, parts in magnitudes.items()},
                trusted_views=total, trusted_anchor_errors=anchor_errors)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root'])/side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    prior_folder = Path(rt['project'])/'runs'/previous.RUN/side
    previous.fit_frozen(prior_folder, side, PARENT_COMMIT)
    parent = torch.load(prior_folder/'head.pt', map_location='cuda', weights_only=True)
    if parent['proof'] != read(prior_folder/'fit.json') or parent['proof']['split_seed'] != SPLIT_SEED:
        raise ValueError('Expected an authorized parent on the same source-U split')
    prior = PhasePreservingFusion().cuda().eval().requires_grad_(False)
    prior.load_state_dict(parent['weights'])
    model = EnvelopePreservingFusion().cuda()
    model.phase_preserving.load_state_dict(prior.state_dict())

    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = FusionInput(*(x[:stage.BATCH[side]] for x in frames[0]))
    native = sample.received if side == 'lora' else pair(sample.received)
    with torch.no_grad():
        native_output = wrapper(native)
        expected = model(*sample)
        if native_output.dtype != native.dtype or native_output.shape != native.shape:
            raise ValueError('Amplitude-envelope edit changed the native interface')
        torch.testing.assert_close(native_output, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
        for output in model.readouts(*sample):
            factor = output * sample.reference.conj()
            phase_error = factor.imag / factor.abs().clamp_min(1.e-8)
            torch.testing.assert_close(phase_error, torch.zeros_like(phase_error), atol=1.e-5, rtol=0.)
            if bool((factor.real < 0.).any()):
                raise ValueError('Expected a positive real gain on the strong branch')
    print('ENVELOPE_PRESERVATION_NATIVE_SMOKE', side, 'PASS', flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(SPLIT_SEED).permutation(len(labels)).tolist(),
                         dtype=torch.long, device=labels.device)
    held, train = order.split((len(order)//5, len(order) - len(order)//5))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Expected Clean subset at original source positions')
    clean_train = (~torch.isin(clean_positions, held)).nonzero().flatten()

    def objective(rows):
        fit = train[rows]
        control = clean_train[rows % len(clean_train)]
        sample = slice_frames(frames, (fit, fit, control))
        count = len(rows)
        readouts = model.readouts(*sample)
        practical, clean = zip(*(wave.split((2*count, count)) for wave in readouts), strict=True)
        guided = teacher(torch.cat(practical)).unflatten(0, (2, 2, count))
        target, trust, low_urban = labels[fit], confidence[fit], low[:, fit]
        reference = base[:, fit]
        identity = torch.stack([recognition_loss(scores, reference, target, trust, low_urban)
                                for scores in guided]).mean()
        keep = keep_margin(guided, reference, target, trust, low_urban)
        clean_drift = sum(stage.pre.drift(wave, sample.reference[-count:]).mean() for wave in clean)
        return identity + .12 * keep + .25 * clean_drift / .025**2

    started = time.monotonic()
    route.joint.optimizer.train_steps(model, objective, labels.device, size=len(train), batch=FIT_BATCH[side], steps=STEPS,
        seed=SEED, lr=LR, label='native-envelope-preservation', dataset=side)
    torch.cuda.synchronize()
    optimization = time.monotonic() - started
    model.eval().requires_grad_(False)
    print('ENVELOPE_PRESERVATION_FIT', side, 'COMPLETE', flush=True)
    started = time.monotonic()
    held_result = audit(prior, model, frames, held, teacher, guidance, FIT_BATCH[side])
    torch.cuda.synchronize()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels), train_packets=len(train),
        held_packets=len(held), seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, native_smoke=True,
        parent_code=PARENT_COMMIT, matched_detail_share=DETAIL_SHARE, margin_cap=MARGIN_CAP,
        parameters=sum(p.numel() for p in model.parameters()), holdout_audit=held_result,
        optimization_seconds=optimization, audit_seconds=time.monotonic() - started, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder/'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    actual = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        parent_code=PARENT_COMMIT, seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, native_smoke=True, real_cache_replay=True)
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError('Source V requires an authorized frozen amplitude-envelope head')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for amplitude-envelope preservation')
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
        raise ValueError('Expected complete same-packet controls')
    controls = previous.frozen(prior, side, PARENT_COMMIT)
    predict_cached(rt, project, folder, side, model, teacher, controls,
        previous.MODES, READOUTS, reference_run=previous.RUN, case_log='ENVELOPE_PRESERVATION_SOURCE_CASE')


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
            row = ('full','native_phase_held',*READOUTS[:i+1])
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
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent amplitude-envelope scores')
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
