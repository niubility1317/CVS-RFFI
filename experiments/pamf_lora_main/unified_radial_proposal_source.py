"""Train shared radial amplitude directions with source-only rival preservation."""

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
from experiments.pamf_lora_main import unified_local_detail_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_envelope_preservation_source import MARGIN_CAP, keep_margin
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler, recognition_loss
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_lora_main.unified_radial_proposal import RadialContext, RadialProposalFusion
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-radial-proposal-source-s2026122301-r01'
MODULE = 'experiments.pamf_lora_main.unified_radial_proposal_source'
STATUS = 'SOURCE_PRACTICAL_RADIAL_PROPOSAL'
PARENT_COMMIT = '0b8a086fdaf3e916dc67810109d5176e93f58f85'
SEED, STEPS, LR = 2026122301, 300, .00035
SPLIT_SEED, FIT_BATCH, TRUST = previous.SPLIT_SEED, previous.FIT_BATCH, previous.TRUST
GPUS = {'lora': 3, 'wisig': 1}
READOUTS = ('observed_amplitude_proposal', 'dual_amplitude_proposal')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable radial proposal run')
    return rt, project, root


@torch.no_grad()
def contexts(model, frames, batch):
    result = []
    for waveform in frames:
        chunks = [model.prepare(*item) for item in zip(*(x.split(batch) for x in waveform), strict=True)]
        result.append(RadialContext(*(torch.cat(parts) for parts in zip(*chunks, strict=True))))
    return tuple(result)


def select_context(frames, rows):
    return RadialContext(*(torch.cat([value[idx] for value, idx in zip(group, rows, strict=True)])
                           for group in zip(*frames, strict=True)))


def compare_to_rival(scores, labels, rival):
    shape = scores.shape[:-1]
    wanted = scores.gather(-1, labels.expand(shape).unsqueeze(-1)).squeeze(-1)
    opposing = scores.gather(-1, rival.expand(shape).unsqueeze(-1)).squeeze(-1)
    return wanted - opposing


def preserve_rival(scores, strong, labels, rival, confidence, low, harmed):
    base = compare_to_rival(strong, labels, rival)
    observed = compare_to_rival(scores, labels, rival)
    stable = (strong.argmax(-1) == labels) & (confidence >= TRUST)
    weight = stable * (1. + .5 * low + 2. * harmed)
    deficit = (base.clamp(0., MARGIN_CAP) - observed).relu() / MARGIN_CAP
    return (weight * deficit.square()).sum() / (scores.shape[0] * weight.sum()).clamp_min(1.)


@torch.no_grad()
def parent_scores(cache, train, teacher, batch):
    pieces = [teacher(select_context(cache[:2], (rows, rows)).prior).unflatten(0, (2, len(rows)))
              for rows in train.split(batch)]
    values = torch.cat(pieces, 1)
    if not bool(values.isfinite().all()):
        raise FloatingPointError('Nonfinite frozen parent guidance')
    return values


@torch.no_grad()
def audit(model, cache, held, teacher, labels, confidence, batch):
    modes = ('parent', *READOUTS)
    repaired = dict.fromkeys(modes, 0)
    harmed = repaired.copy()
    recovered_parent_harms = dict.fromkeys(READOUTS, 0)
    edit_rms = {name: [] for name in modes}
    trusted_views = 0
    for ids in held.split(batch):
        rows = select_context(cache[:2], (ids, ids))
        expected, trusted = labels[ids].repeat(2), confidence[ids].repeat(2) >= TRUST
        original = teacher(rows.reference).argmax(1) == expected
        old = teacher(rows.prior).argmax(1) == expected
        prior_harm = original & ~old & trusted
        trusted_views += int(trusted.sum())
        for mode, wave in zip(modes, (rows.prior, *model.propose(rows)), strict=True):
            hit = old if mode == 'parent' else teacher(wave).argmax(1) == expected
            repaired[mode] += int((~original & hit & trusted).sum())
            harmed[mode] += int((original & ~hit & trusted).sum())
            if mode != 'parent':
                recovered_parent_harms[mode] += int((prior_harm & hit).sum())
            edit_rms[mode].append((rms(wave-rows.reference)/rms(rows.reference)).flatten())
    return dict(repaired=repaired, harmed=harmed, recovered_parent_harms=recovered_parent_harms,
                trusted_views=trusted_views, median_edit_rms={k: float(torch.cat(v).median()) for k,v in edit_rms.items()})


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root'])/side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    prior = Path(rt['project'])/'runs'/previous.RUN/side
    previous.fit_frozen(prior, side, PARENT_COMMIT)
    saved = torch.load(prior/'head.pt', map_location='cuda', weights_only=True)
    if saved['proof'] != read(prior/'fit.json') or saved['proof']['split_seed'] != SPLIT_SEED:
        raise ValueError('Expected a native source-only parent on the same physical split')
    model = RadialProposalFusion().cuda()
    model.parent.load_state_dict(saved['weights'])
    model.parent.eval()
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = FusionInput(*(w[:stage.BATCH[side]] for w in frames[0]))
    native = sample.received if side == 'lora' else pair(sample.received)
    with torch.no_grad():
        expected = model.parent.readouts(*sample)[0]
        for output in model.readouts(*sample):
            torch.testing.assert_close(output, expected, rtol=1.e-5, atol=1.e-6)
        actual = wrapper(native)
        if actual.dtype != native.dtype or actual.shape != native.shape:
            raise ValueError('Radial proposal changed the native IQ interface')
        torch.testing.assert_close(actual, expected if side=='lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
    print('RADIAL_PROPOSAL_NATIVE_SMOKE', side, 'PASS', flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(SPLIT_SEED).permutation(len(labels)).tolist(),
                         dtype=torch.long, device=labels.device)
    size_held = len(order)//5
    held, train = order.split((size_held, len(order)-size_held))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Expected the original source Clean subset')
    clean_train = (~torch.isin(clean_positions, held)).nonzero().flatten()
    batch = FIT_BATCH[side]
    started = time.monotonic()
    cache = contexts(model, frames, batch)
    old_scores = parent_scores(cache, train, teacher, batch)
    target = labels[train]
    trusted = confidence[train] >= TRUST
    rivals = old_scores.masked_fill(F.one_hot(target, old_scores.shape[-1]).bool(), -torch.inf).argmax(-1)
    strong_hit, prior_hit = base[:, train].argmax(-1) == target, old_scores.argmax(-1) == target
    previous_harm = strong_hit & ~prior_hit & trusted
    previous_repair = ~strong_hit & prior_hit & trusted
    sampler = failure_sampler(np.asarray((previous_harm | previous_repair).any(0).cpu().tolist(), dtype=bool))
    torch.cuda.synchronize()
    prepared = time.monotonic() - started

    def objective(rows):
        idx = train[rows]
        clean_ids = clean_train[rows % len(clean_train)]
        values = select_context(cache, (idx, idx, clean_ids))
        count = len(rows)
        practical, clean = zip(*(wave.split((2*count, count)) for wave in model.propose(values)), strict=True)
        observed = teacher(torch.cat(practical)).unflatten(0, (2, 2, count))
        expected, certainty, urban = labels[idx], confidence[idx], low[:, idx]
        reference = base[:, idx]
        recognition = torch.stack([recognition_loss(scores, reference, expected, certainty, urban)
                                   for scores in observed]).mean()
        keep = keep_margin(observed, reference, expected, certainty, urban)
        rival = preserve_rival(observed, reference, expected, rivals[:, rows], certainty, urban, previous_harm[:, rows])
        clean_drift = torch.stack([stage.pre.drift(x, values.reference[-count:]).mean() for x in clean]).mean()
        return recognition + .10 * keep + .18 * rival + .25 * clean_drift / .025**2

    started = time.monotonic()
    route.joint.optimizer.train_steps(model.proposal, objective, labels.device, size=len(train), batch=batch, steps=STEPS,
        seed=SEED, lr=LR, label='native-radial-proposal', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    optimization = time.monotonic() - started
    model.eval().requires_grad_(False)
    print('RADIAL_PROPOSAL_FIT', side, 'COMPLETE', flush=True)
    started = time.monotonic()
    held_result = audit(model, cache, held, teacher, labels, confidence, batch)
    torch.cuda.synchronize()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels), train_packets=len(train),
        held_packets=len(held), seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, native_smoke=True,
        parent_code=PARENT_COMMIT, parent_frozen=True, new_parameters=sum(p.numel() for p in model.proposal.parameters()),
        guided_parent_harms=int(previous_harm.sum()), guided_parent_repairs=int(previous_repair.sum()),
        holdout_audit=held_result, precompute_seconds=prepared, optimization_seconds=optimization,
        audit_seconds=time.monotonic()-started, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder/'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    actual = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        parent_code=PARENT_COMMIT, seed=SEED, split_seed=SPLIT_SEED, steps=STEPS, native_smoke=True,
        parent_frozen=True, real_cache_replay=True)
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError('Source V requires a frozen native radial proposal')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for radial amplitude proposal')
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
        READOUTS, reference_run=previous.RUN, case_log='RADIAL_PROPOSAL_SOURCE_CASE')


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
            row = ('full','packet_detail_gate',*READOUTS[:i+1])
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
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent radial proposal scores')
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
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('operation')](**args)
