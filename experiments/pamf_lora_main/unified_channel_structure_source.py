"""Paired architecture comparison over native Practical and distinct source channel families."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_channel_stress as stress
from experiments.pamf_lora_main import unified_hard_pair_curriculum as risk
from experiments.pamf_lora_main import unified_native_iq_guard_source as provenance
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_channel_structure import StructuredChannelCorrection
from experiments.pamf_lora_main.unified_coarse_fusion import CoarseCorrection, UnifiedCoarseFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-channel-structure-source-s2026120351-r01'
MODULE = 'experiments.pamf_lora_main.unified_channel_structure_source'
SEED, STEPS = 2026120351, 360
GPUS = {'lora': 2, 'wisig': 6}
BATCH = {'lora': 8, 'wisig': 32}
COUNT = {'lora': 300, 'wisig': 360}
HEADS = ('time_only', 'structured')
MODES = ('direct', 'full', *HEADS)
parent = provenance.parent
stage, pre, cache = parent.stage, parent.pre, parent.cache
validation, VIEWS = stage.validation, stage.VIEWS
route = validation.route
read, write = parent.read, parent.write
CHALLENGE = tuple(f'{family}/{"stress" if hard else "nominal"}' for family, hard in stress.CHALLENGE)
CASES = (*VIEWS, *CHALLENGE)


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable matched structure experiment')
    return rt, project, root


def waveform_error(output, clean):
    dot = (output * clean.conj()).mean(-1).abs().square()
    power = output.abs().square().mean(-1) * clean.abs().square().mean(-1)
    return (1. - dot / power.clamp_min(1.e-12)).clamp(0., 1.)


def two_outputs(model, heads, raw):
    frame = model.prepare(raw)
    control, _, ok, fixed = model.restore_prepared(raw, frame, heads[0], include_reference=True)
    candidate, _, valid = model.restore_prepared(raw, frame, heads[1])
    return fixed, control, candidate, ok & valid


@torch.no_grad()
def synthetic_fit(clean):
    observed = torch.empty_like(clean)
    for k, family in enumerate(stress.FIT_FAMILIES):
        observed[k::len(stress.FIT_FAMILIES)] = stress.receive(
            clean[k::len(stress.FIT_FAMILIES)], family, False, SEED+k)
    return observed


def fit(rt, side, ids, model, heads, teacher):
    folder = Path(rt['run_root']) / side
    device = next(model.parameters()).device
    fit_ids, _ = cache.previous.fit_and_used(np.asarray(ids))
    clean, practical, clean_logits, received_logits = cache.load_fit(rt, side, fit_ids, device)
    batch = BATCH[side]
    with torch.no_grad():
        raw = practical[:batch]
        native = pair(raw) if side == 'wisig' else raw
        for head in heads:
            check = UnifiedCoarseFusion(model.model, model.anchor, head).eval()
            result = check(native)
            if result.shape != native.shape or result.dtype != native.dtype:
                raise ValueError('Structure changed the original native layout')
        fixed, standard, structured, finite = two_outputs(model, heads, raw)
        if not bool(finite):
            raise ValueError('Structure smoke yielded invalid waveforms')
        torch.testing.assert_close(fixed, standard, rtol=0, atol=0)
        torch.testing.assert_close(fixed, structured, rtol=0, atol=0)
        logits = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(logits, torch.cat((clean_logits[:batch], received_logits[:batch])),
                                   rtol=1.e-5, atol=1.e-5)
    print('CHANNEL_STRUCTURE_NATIVE_SMOKE', side, 'PASS', flush=True)
    start = time.monotonic()
    synthetic = synthetic_fit(clean)
    fixed_wave, fixed_scores = pre.reference_views(model.model, teacher, practical, synthetic, model.anchor, batch)
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    hard = np.asarray((fixed_scores.argmax(-1) != labels[None]).any(0).cpu().tolist(), dtype=bool)
    sampler = risk.failure_sampler(hard)
    clean_reference = clean[::5]
    with torch.no_grad():
        fixed_clean = torch.cat([pre.branch_waveform(model.model, x, model.anchor)
                                 for x in clean_reference.split(batch)])
    prepared = time.monotonic()

    def loss(indices):
        clean_rows = indices % len(clean_reference)
        raw = torch.cat((practical[indices], synthetic[indices], clean_reference[clean_rows]))
        frame = model.prepare(raw)
        observed = [model.restore_prepared(raw, frame, head) for head in heads]
        if not all(bool(row[2]) for row in observed):
            raise FloatingPointError('Nonfinite matched structure forward')
        results = [values.chunk(3) for values, _, _ in observed]
        predictions = teacher(torch.cat([iq for result in results for iq in result[:2]])).reshape(2, 2, len(indices), -1)
        subset = fixed_scores[:, indices]
        label, cert = labels[indices], confidence[indices]
        importance = torch.stack((indices % 6 == 5, torch.zeros_like(indices, dtype=torch.bool)))
        terms = []
        for scores, (a, b, identity) in zip(predictions.unbind(0), results, strict=True):
            recognition = risk.recognition_loss(scores, subset, label, cert, importance)
            trusted = pre.drift(torch.stack((a, b)), fixed_wave[:, indices]).mean() / (.075 ** 2)
            protect = pre.drift(identity, fixed_clean[clean_rows]).mean() / (.05 ** 2)
            fidelity = .5 * (waveform_error(a, clean[indices]).mean() + waveform_error(b, clean[indices]).mean())
            terms.append(recognition + .10 * trusted + .50 * protect + .10 * fidelity)
        return sum(terms)

    route.joint.optimizer.train_steps(heads, loss, device, size=len(fit_ids), batch=batch,
                                     steps=STEPS, seed=SEED, lr=.0003, label='channel-structure',
                                     dataset=side, clip_modules=tuple(heads), sample_indices=sampler)
    torch.cuda.synchronize()
    heads.eval().requires_grad_(False)
    proof = dict(status='SOURCE_CHANNEL_STRUCTURES_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', fit_cases=list(stress.FIT_FAMILIES), fit_packets=len(fit_ids),
                 anchors=parent.stage.validation.route.CONTROLS[side], steps=STEPS,
                 matched_parameters={name:sum(p.numel() for p in head.parameters())
                                     for name,head in zip(HEADS, heads, strict=True)},
                 training_seconds=time.monotonic()-prepared, preparation_seconds=prepared-start,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, reader_updated=False)
    with (folder/'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=heads.state_dict()), stream)
    write(folder/'fit.json', proof)


def sample_v(ids, rx, days, count):
    rng = np.random.default_rng(SEED)
    sessions = np.unique(np.stack((rx, days), axis=1), axis=0)
    if count % len(sessions):
        raise ValueError('Expected a balanced source receiver/date quota')
    quota = count // len(sessions)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero((rx == r) & (days == d)), quota, replace=False)
                                   for r,d in sessions]))


@torch.no_grad()
def predict_v(rt, project, side, model, heads, teacher, *, modes=MODES, cases=CASES, count=COUNT,
              native_prediction=None):
    previous = parent.frozen(project/'runs'/parent.HARD_RUN, side, provenance.HARD_COMMIT)
    observations = provenance.source_observations(project, side, previous)
    ids, rx, days, _ = previous
    rows = np.arange(len(ids)) if len(ids) == count[side] else sample_v(ids, rx, days, count[side])
    def load(view):
        native = provenance.native_tensor(validation.load_array(observations, view)[rows]).cuda()
        validate_native_iq(native)
        return complex_iq(native) if side == 'wisig' else native
    clean = load('clean')
    def batch_prediction(native):
        raw = complex_iq(native) if side == 'wisig' else native
        return two_outputs(model, heads, raw)
    graph = GraphCache(batch_prediction if native_prediction is None else native_prediction, validator=validate_native_iq)
    all_pred, all_errors = [], []
    started = time.monotonic()
    for i, name in enumerate(cases):
        values = load(name) if i < len(VIEWS) else stress.receive(
            clean, *stress.CHALLENGE[i-len(VIEWS)], SEED+500+i)
        outcomes, errors = [], []
        for start in range(0, len(values), BATCH[side]):
            raw = values[start:start+BATCH[side]]
            native = pair(raw) if side == 'wisig' else raw
            fixed, control, candidate, valid = graph(native)
            if not bool(valid):
                raise FloatingPointError('Invalid frozen source waveform')
            arms = (raw, fixed, control, candidate)
            scores = teacher(torch.cat(arms))
            if scores.shape != (len(arms)*len(raw), validation.CLASSES_PER_SIDE[side]) or not bool(scores.isfinite().all()):
                raise ValueError('Unexpected frozen-reader output')
            prediction = scores.argmax(1).reshape(len(arms), len(raw))
            outcomes.append(np.asarray(prediction.cpu().tolist(), dtype=np.int16))
            ref = clean[start:start+len(raw)]
            errors.append(np.asarray(torch.stack([waveform_error(wave, ref) for wave in arms]).cpu().tolist(),
                                     dtype=np.float32))
        all_pred.append(np.concatenate(outcomes, axis=1))
        all_errors.append(np.concatenate(errors, axis=1))
        print('CHANNEL_STRUCTURE_SOURCE_CASE', side, name, len(rows), flush=True)
    folder = Path(rt['run_root']) / side
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids[rows], rx=rx[rows], days=days[rows], predictions=np.stack(all_pred),
                 waveform=np.stack(all_errors))
    write(folder/'predictions-frozen.json', dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
          dataset=side, count=len(rows), source_role='V', cases=list(cases), modes=list(modes),
          code_commit=rt['code_commit'], source_truth_reads=0, target_reads=0,
          source_prediction_seconds=time.monotonic()-started))


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for structure comparison')
    numerical_policy()
    torch.manual_seed(SEED)
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    model = UnifiedCoarseFusion(fixed, stage.load_anchor(project, side)).cuda().eval()
    heads = nn.ModuleList((CoarseCorrection(width=30), StructuredChannelCorrection())).cuda().eval()
    fit(rt, side, ids, model, heads, teacher)
    predict_v(rt, project, side, model, heads, teacher)


def frozen(root, side, commit, *, modes=MODES, steps=STEPS, cases=CASES, count=COUNT):
    folder = root / side
    evidence = read(folder/'predictions-frozen.json')
    expected = dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN', dataset=side, count=count[side],
                    source_role='V', cases=list(cases), modes=list(modes), code_commit=commit,
                    source_truth_reads=0, target_reads=0)
    fit_proof = read(folder/'fit.json')
    if (any(evidence.get(k) != v for k,v in expected.items()) or fit_proof['steps'] != steps
            or fit_proof['code_commit'] != commit or fit_proof['source_v_reads'] or fit_proof['target_reads']):
        raise ValueError('Matched structure predictions and training are incomplete')
    with np.load(folder/'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, prediction, err = (data[k] for k in ('ids','rx','days','predictions','waveform'))
    if (not validation.valid_ids(ids, count[side]) or rx.shape != ids.shape or days.shape != ids.shape
            or prediction.shape != (len(cases),len(modes),len(ids)) or prediction.dtype.kind != 'i'
            or prediction.min() < 0 or prediction.max() >= validation.CLASSES_PER_SIDE[side]
            or err.shape != prediction.shape or not np.isfinite(err).all() or err.min() < 0. or err.max() > 1.):
        raise ValueError('Incomplete native challenge matrix')
    return ids, rx, days, prediction, err


def report_cases(prediction, truth, errors, *, modes=MODES, cases=CASES):
    correct = prediction == truth[None,None,:]
    out = {}
    for i, view in enumerate(cases):
        hits = correct[i]
        paired = {}
        for column, key in enumerate(modes[1:-1], 1):
            repaired = int((hits[-1] & ~hits[column]).sum())
            harmed = int((~hits[-1] & hits[column]).sum())
            paired[key] = dict(repaired=repaired, harmed=harmed, net=repaired-harmed)
        out[view] = dict(count=len(truth), correct=dict(zip(modes,hits.sum(1).tolist(),strict=True)),
            structured_paired=paired, waveform_mean=dict(zip(modes,errors[i].mean(1).tolist(),strict=True)),
            waveform_p95=dict(zip(modes,np.quantile(errors[i],.95,axis=1).tolist(),strict=True)))
    return out


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != 'SOURCE_CHANNEL_STRUCTURE_FROZEN':
        raise ValueError('Source truth requires both complete freezes and a CPU scorer')
    evaluated = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in evaluated.items():
        truth = validation.source_truth(project, side, ids, rx)
        practical = summarize(prediction[:len(VIEWS)], truth, rx, days, MODES, draws=2000, seed=SEED)
        cases = report_cases(prediction, truth, errors)
        families = {}
        for family in stress.FAMILIES:
            selected = [row for name,row in cases.items() if name.startswith(family+'/')]
            families[family] = dict(fit_family=family in stress.FIT_FAMILIES,
                structured_net_vs_full=sum(row['structured_paired']['full']['net'] for row in selected),
                structured_net_vs_time=sum(row['structured_paired']['time_only']['net'] for row in selected))
        write(root/side/'source-scores.json', dict(status='SOURCE_CHANNEL_STRUCTURE_SCORED', dataset=side,
              truth_last=True, target_reads=0, practical=practical, cases=cases, synthetic_families=families))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status='SOURCE_CHANNEL_STRUCTURE_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)], check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        results = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(r['status'] != 'SOURCE_CHANNEL_STRUCTURE_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Incomplete structure comparison')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status='SOURCE_CHANNEL_STRUCTURE_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status='SOURCE_CHANNEL_STRUCTURE_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
