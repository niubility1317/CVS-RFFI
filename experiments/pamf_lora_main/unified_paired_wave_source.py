"""Test paired waveform supervision on one complete native Practical fusion graph."""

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
from experiments.pamf_lora_main import unified_dual_exchange_source as dual
from experiments.pamf_lora_main import unified_gain_orbit_source as gain
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-paired-wave-source-s2026122151-r01'
MODULE = 'experiments.pamf_lora_main.unified_paired_wave_source'
STATUS = 'SOURCE_PRACTICAL_PAIRED_WAVE'
GPUS, FIT_BATCH = {'lora': 3, 'wisig': 7}, {'lora': 4, 'wisig': 16}
SEED, STEPS, LR = 2026122151, 360, .00045
ARMS = {'matched': 0., 'paired_wave': .5}
NEW = ('other', *ARMS)
MODES = (*gain.parent.MODES, *NEW)
stage, read, write, route = gain.stage, gain.read, gain.write, gain.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical paired-wave source run')
    return rt, project, root


def time_frequency_signature(wave):
    """Observe local power shape and relative phase in the original sample grid."""
    blocks = wave.unflatten(-1, (-1, 32))
    power = blocks.abs().square().mean(-1, keepdim=True).clamp_min(1.e-8)
    spectrum = (torch.fft.fft(blocks, norm='ortho').abs().square() / power).log1p()
    corr = tuple((blocks[..., lag:] * blocks[..., :-lag].conj()).mean(-1, keepdim=True) / power
                 for lag in (1, 4, 8))
    return torch.cat((spectrum, *(v for c in corr for v in (c.real, c.imag))), -1)


def paired_wave_loss(waves, clean_features, weight):
    first, second = time_frequency_signature(waves).unbind(0)
    clean = F.smooth_l1_loss(first, clean_features, reduction='none', beta=.2)
    clean = clean + F.smooth_l1_loss(second, clean_features, reduction='none', beta=.2)
    same = F.smooth_l1_loss(first, second, reduction='none', beta=.2)
    per_packet = (.25 * clean + .5 * same).mean((-1, -2))
    return (per_packet * weight).sum() / weight.sum().clamp_min(1.e-8)


@torch.no_grad()
def native_smoke(side, fixed, anchor, model, teacher, clean, raw, clean_logits, raw_logits):
    n = FIT_BATCH[side]
    original = stage.pre.branch_waveform(fixed, raw[:n], anchor)
    native = raw[:n] if side == 'lora' else pair(raw[:n])
    deployed = model(native)
    expected = original if side == 'lora' else pair(original)
    if native.shape != deployed.shape or native.dtype != deployed.dtype:
        raise ValueError('Source-only native smoke changed packet representation')
    torch.testing.assert_close(deployed, expected, rtol=0, atol=0)
    actual = teacher(torch.cat((clean[:n], raw[:n])))
    torch.testing.assert_close(actual, torch.cat((clean_logits[:n], raw_logits[:n])), atol=1.e-5, rtol=1.e-5)
    print('PRACTICAL_PAIRED_WAVE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def prepare_fit(rt, side, source, ids, spawn, fixed, anchor, model, teacher):
    start = time.monotonic()
    device = next(model.fusion.parameters()).device
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, device)
    native_smoke(side, fixed, anchor, model, teacher, clean, raw, clean_logits, raw_logits)
    packets = route.joint.source_io.packet_arrays(source, fit_ids, side)
    partner = stage.pre.partner_observations(packets, fit_ids, side, spawn, practical_partner=dual.risk.PARTNER)
    simulated = time.monotonic()
    graph = GraphCache(model.native_references, validator=validate_native_iq)
    frames = tuple(dual.prepare(x, graph, side, stage.BATCH[side]) for x in (raw, partner, clean[::5]))
    classification = []
    for frame in frames[:2]:
        scores = []
        for ref, other in zip(frame.reference.split(stage.BATCH[side]),
                              frame.alternate.split(stage.BATCH[side]), strict=True):
            value = teacher(torch.cat((ref, other)))
            if not bool(value.isfinite().all()):
                raise FloatingPointError('Invalid frozen paired-wave source classifier')
            scores.append(value.unflatten(0, (2, len(ref))))
        classification.append(torch.cat(scores, dim=1))
    fixed_scores, other_scores = torch.stack(classification, dim=1).unbind(0)
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    joint_wrong = (fixed_scores.argmax(-1) != labels) & (other_scores.argmax(-1) != labels)
    low = dual.risk.low_urban_mask(len(fit_ids), device)
    cost = dict(simulate_seconds=simulated - start, reference_seconds=time.monotonic() - simulated)
    return frames, fixed_scores, labels, confidence, joint_wrong, low, time_frequency_signature(clean), cost


def fit(rt, side, source, ids, spawn, fixed, anchor, prototype, teacher):
    prepared = prepare_fit(rt, side, source, ids, spawn, fixed, anchor, prototype, teacher)
    frames, reference, labels, confidence, joint_wrong, low, clean_features, timing = prepared
    device = labels.device
    sample = dual.risk.failure_sampler(np.asarray(joint_wrong.any(0).cpu().tolist(), dtype=bool))
    heads, durations = {}, {}
    print('PRACTICAL_PAIRED_WAVE_CONTEXTS', side, len(labels), int(joint_wrong.sum()), flush=True)
    for arm, weight in ARMS.items():
        head = copy.deepcopy(prototype.fusion)

        def objective(rows):
            length = len(rows)
            clean_rows = rows % len(frames[-1].reference)
            selected = (rows, rows, clean_rows)
            batch = FusionInput(*(torch.cat([x[i] for x, i in zip(fields, selected, strict=True)])
                                  for fields in zip(*frames, strict=True)))
            output = head(*batch)
            signal, clean_out = output.split((2 * length, length))
            scores = teacher(signal).unflatten(0, (2, length))
            labels_now, confidence_now = labels[rows], confidence[rows]
            fixed = reference[:, rows]
            recognition = dual.risk.recognition_loss(scores, fixed, labels_now, confidence_now, low[:, rows])
            agreement = dual.paired_consistency(scores, confidence_now)
            preserved = stage.pre.drift(signal, batch.reference[:2*length]).reshape(2, length)
            keep = (preserved * (fixed.argmax(-1) == labels_now)).mean()
            clean_keep = stage.pre.drift(clean_out, batch.reference[2*length:]).mean()
            objective = recognition + .20 * agreement + .12 * keep / .08**2 + .35 * clean_keep / .05**2
            if weight:
                priority = confidence_now * (1. + joint_wrong[:, rows].float().mean(0))
                objective = objective + weight * paired_wave_loss(
                    signal.unflatten(0, (2, length)), clean_features[rows], priority)
            return objective

        started = time.monotonic()
        route.joint.optimizer.train_steps(head, objective, device, size=len(labels), batch=FIT_BATCH[side],
                                         steps=STEPS, seed=SEED, lr=LR, label=arm, dataset=side, sample_indices=sample)
        torch.cuda.synchronize(device)
        durations[arm] = time.monotonic() - started
        heads[arm] = head.eval().requires_grad_(False)
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], steps=STEPS,
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
                 seed=SEED, arms=ARMS, input_views=list(stage.VIEWS[1:]), reference=route.CONTROLS[side],
                 joint_pseudo_failures=int(joint_wrong.sum()), fit_seconds=durations, **timing,
                 parameters=sum(p.numel() for p in prototype.fusion.parameters()))
    out = Path(rt['run_root']) / side
    with (out / 'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights={k: v.state_dict() for k,v in heads.items()}), stream)
    write(out / 'fit.json', proof)
    return heads


def fit_proof(root, side, code):
    proof = read(root / side / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, steps=STEPS,
                    source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                    fit_packets=stage.cache.FIT_COUNT, seed=SEED, arms=ARMS,
                    input_views=list(stage.VIEWS[1:]), reference=route.CONTROLS[side])
    if any(proof.get(k) != value for k, value in expected.items()):
        raise ValueError('Expected a frozen source-only paired-wave head')
    return proof


def load_candidate(project, side, device, *, code, arm='paired_wave'):
    root = project / 'runs' / RUN
    proof = fit_proof(root, side, code)
    payload = torch.load(root / side / 'heads.pt', weights_only=True, map_location='cpu')
    if payload['proof'] != proof or set(payload['weights']) != set(ARMS):
        raise ValueError('Inconsistent archived paired-wave head')
    model = PracticalDualExchange(route.load_model(project, side, device), stage.matched.stage.load_anchor(project, side))
    model.fusion.load_state_dict(payload['weights'][arm], strict=True)
    return model.to(device).eval().requires_grad_(False)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected registered paired-wave GPU')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    prototype = PracticalDualExchange(fixed, anchor).cuda().eval()
    heads = fit(rt, side, source, ids, spawn, fixed, anchor, prototype, teacher)

    def native_prediction(native):
        frame, valid = prototype.prepare(complex_iq(native) if native.ndim == 3 else native)
        waves = (frame.alternate, *(head(*frame) for head in heads.values()))
        return (*waves, valid & torch.stack([wave.isfinite().all() for wave in waves]).all())

    stage.predict_v(rt, project, side, fixed, anchor, NEW, teacher, modes=MODES,
                    cached_modes=gain.parent.MODES, parent_run=gain.parent.RUN,
                    parent_commit=gain.replication.MERGE_COMMIT, parent_frozen=gain.parent.frozen,
                    native_prediction=native_prediction)


def frozen(root, side, code):
    fit_proof(root, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both datasets must freeze before independent CPU truth')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = gain.validation.source_truth(project, side, ids, rx)
        ref, other = (prediction[:, MODES.index(k)] == truth for k in ('full', 'other'))
        comparisons, coverage = {}, {}
        for arm in ARMS:
            base = ('full', 'half_strength_merge')
            names = (*base, 'matched', arm) if arm == 'paired_wave' else (*base, arm)
            cols = [MODES.index(k) for k in names]
            summary = summarize(prediction[:,cols], truth, rx, days, names, draws=2000, seed=SEED)
            comparisons[arm] = dict(scores=summary, passes=gain.replication.panel.parent.stage.qualifies(summary))
            valid = prediction[:, MODES.index(arm)] == truth
            coverage[arm] = gain.counts(ref, other, valid[:,None])
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, coverage=coverage,
              cases=stage.matched.report_cases(prediction, truth, errors, modes=MODES, cases=stage.VIEWS)))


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
        results = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(r['status'] != f'{STATUS}_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Missing independent paired-wave source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {arm:{k:v['comparisons'][arm]['passes'] for k,v in results.items()} for arm in ARMS}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('dispatch','worker','score'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('operation')](**args)
