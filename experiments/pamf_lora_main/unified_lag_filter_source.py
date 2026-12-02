"""Fit a native lag filter from reusable lawful source-U branch and teacher tensors."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_paired_wave_source as parent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_lag_filter import LagResidualFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-lag-filter-source-s2026122171-r02'
CACHE_RUN = '20261202-phase1-unified-practical-lag-filter-source-s2026122171-r01'
MODULE = 'experiments.pamf_lora_main.unified_lag_filter_source'
STATUS = 'SOURCE_PRACTICAL_LAG_FILTER'
PARENT_COMMIT = '99ec4f41a7921696c9de48cd5087848c978a209b'
GPUS = {'lora': 5, 'wisig': 7}
READOUTS = ('lag_off', 'lag_filter')
MODES = (*parent.MODES, *READOUTS)
EVAL_SEED = 2026122171
stage, route, read, write = parent.stage, parent.route, parent.read, parent.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical lag-filter source run')
    return rt, project, root


def cache_contract(side, ids, frozen_sources):
    return dict(dataset=side, purpose='practical-native-frozen-fit-v1', role='U_s',
                packet_ids=np.asarray(ids).tolist(), partner=list(parent.dual.risk.PARTNER),
                source_tx_reads=0, source_v_reads=0, target_reads=0, backbone=route.parent.RUN,
                backbone_commit=route.PARENT_COMMIT, preparation_commit=PARENT_COMMIT,
                strong_reference=route.CONTROLS[side], frozen_sources=frozen_sources)


def save_cache(path, frames, guidance, contract):
    payload = dict(contract=contract, frames=[[x.detach().cpu().contiguous() for x in frame] for frame in frames],
                   guidance=[x.detach().cpu().contiguous() for x in guidance])
    with path.open('xb') as stream:
        torch.save(payload, stream)


def load_cache(path, contract, device):
    start = time.monotonic()
    archive = torch.load(str(path), weights_only=True, map_location='cpu', mmap=True)
    if archive.get('contract') != contract:
        raise ValueError('Source-U fit cache does not match the frozen branch, fit IDs or teacher')
    count = len(contract['packet_ids'])
    width, classes = (8192, 10) if contract['dataset'] == 'lora' else (256, 6)
    if len(archive['frames']) != 3:
        raise ValueError('Fit cache requires both Practical views and the fixed Clean subset')
    for bundle, n in zip(archive['frames'], (count, count, (count + 4)//5), strict=True):
        if len(bundle) != len(FusionInput._fields) or any(
                x.dtype != torch.complex64 or x.shape != (n, width) for x in bundle):
            raise ValueError('Cached source U waveforms are not native or complete')
    scores, labels, confidence, jointly_wrong, low = archive['guidance']
    if (scores.shape != (2, count, classes) or labels.shape != (count,)
            or confidence.shape != (count,) or jointly_wrong.shape != (2, count)
            or low.shape != (2, count) or labels.dtype != torch.long
            or jointly_wrong.dtype != torch.bool or low.dtype != torch.bool):
        raise ValueError('Cached source U recognition guidance differs from the fit matrix')
    frames = tuple(FusionInput(*(x.to(device) for x in bundle)) for bundle in archive['frames'])
    guide = tuple(x.to(device) for x in archive['guidance'])
    return frames, guide, time.monotonic() - start


def prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, out):
    zero_head = PracticalDualExchange(fixed, anchor).cuda().eval()
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    contract = cache_contract(side, fit_ids, rt['frozen_sources'])
    retained = Path(rt['project'])/'runs'/CACHE_RUN/side/'source-u-contexts.pt'
    if retained.is_file():
        started = time.monotonic()
        clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, 'cuda')
        parent.native_smoke(side, fixed, anchor, zero_head, teacher, clean, raw, clean_logits, raw_logits)
        frames, guidance, loaded = load_cache(retained, contract, 'cuda')
        torch.testing.assert_close(frames[0].received[:1], raw[:1], rtol=0, atol=0)
        elapsed = time.monotonic() - started
        return frames, guidance, dict(simulate_seconds=0., reference_seconds=0., cache_write_seconds=0.,
                                    cache_load_seconds=loaded, cache_setup_seconds=elapsed,
                                    cache_bytes=retained.stat().st_size, cache_source=CACHE_RUN,
                                    real_cache_replay=True)

    frames, scores, labels, confidence, joint_wrong, low, _, preparing = parent.prepare_fit(
        rt, side, source, ids, spawn, fixed, anchor, zero_head, teacher)
    guidance = (scores, labels, confidence, joint_wrong, low)
    witness = tuple(x[:1].detach().cpu() for frame in frames for x in frame)
    cache = out/'source-u-contexts.pt'
    start = time.monotonic()
    save_cache(cache, frames, guidance, contract)
    saved = time.monotonic() - start
    del frames, guidance, scores, labels, confidence, joint_wrong, low
    frames, guidance, loaded = load_cache(cache, contract, 'cuda')
    for first, values in zip(witness, (x for frame in frames for x in frame), strict=True):
        torch.testing.assert_close(first, values[:1].cpu(), rtol=0, atol=0)
    return frames, guidance, dict(**preparing, cache_write_seconds=saved, cache_load_seconds=loaded,
                                cache_setup_seconds=sum(preparing.values()) + saved + loaded,
                                cache_bytes=cache.stat().st_size, cache_source=RUN, real_cache_replay=True)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher, *,
        make_head=LagResidualFusion, fit_status=STATUS, label='lag-filter'):
    out = Path(rt['run_root'])/side
    frames, guide, time_parts = prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, out)
    reference, labels, confidence, joint_wrong, low = guide
    model = PracticalDualExchange(fixed, anchor).cuda().eval()
    model.fusion = make_head().cuda()
    first = frames[0]
    smoke_size = stage.BATCH[side]
    raw = first.received[:smoke_size]
    native = raw if side == 'lora' else pair(raw)
    with torch.no_grad():
        actual = model(native)
        expected = first.reference[:smoke_size]
        torch.testing.assert_close(actual, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
        logits = teacher(torch.cat((expected, first.alternate[:smoke_size])))[:smoke_size]
        torch.testing.assert_close(logits, reference[0,:smoke_size], rtol=1.e-5, atol=1.e-5)
    smoke = 'PRACTICAL_LAG_FILTER_SMOKE' if fit_status == STATUS else f'{fit_status}_SMOKE'
    print(smoke, side, 'PASS', flush=True)
    sampler = parent.dual.risk.failure_sampler(np.asarray(joint_wrong.any(0).cpu().tolist(), dtype=bool))

    def objective(rows):
        n = len(rows)
        clean_rows = rows % len(frames[-1].reference)
        selected = (rows, rows, clean_rows)
        items = FusionInput(*(torch.cat([x[i] for x, i in zip(fields, selected, strict=True)])
                              for fields in zip(*frames, strict=True)))
        restored, clean = model.fusion(*items).split((2*n, n))
        predicted = teacher(restored).unflatten(0, (2,n))
        expected, name, trust = reference[:,rows], labels[rows], confidence[rows]
        identity = parent.dual.risk.recognition_loss(predicted, expected, name, trust, low[:,rows])
        agreement = parent.dual.paired_consistency(predicted, trust)
        retained = stage.pre.drift(restored, items.reference[:2*n]).reshape(2,n)
        retain = (retained * (expected.argmax(-1) == name)).mean()
        clean_drift = stage.pre.drift(clean, items.reference[2*n:]).mean()
        return identity + .20*agreement + .12*retain/.08**2 + .35*clean_drift/.05**2

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.fusion, objective, labels.device, size=len(labels),
                                     batch=parent.FIT_BATCH[side], steps=parent.STEPS, seed=parent.SEED,
                                     lr=parent.LR, label=label, dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    proof = dict(status=f'{fit_status}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], steps=parent.STEPS,
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
                 seed=parent.SEED, inputs_reloaded_from_cache=True, train_seconds=time.monotonic()-start,
                 parameters=sum(p.numel() for p in model.fusion.parameters()), **time_parts)
    with (out/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.fusion.state_dict()), stream)
    write(out/'fit.json', proof)
    return model.eval().requires_grad_(False)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected registered lag-filter GPU')
    numerical_policy()
    torch.manual_seed(parent.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    model = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)

    def native_prediction(native):
        frame, valid = model.prepare(complex_iq(native) if native.ndim == 3 else native)
        waves = model.fusion.readouts(*frame)
        return (*waves, valid & torch.stack([wave.isfinite().all() for wave in waves]).all())

    stage.predict_v(rt, project, side, fixed, anchor, READOUTS, teacher, modes=MODES,
                    cached_modes=parent.MODES, parent_run=parent.RUN, parent_commit=PARENT_COMMIT,
                    parent_frozen=parent.frozen, native_prediction=native_prediction)


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    if proof['status'] != f'{STATUS}_WEIGHTS_FROZEN' or not proof['inputs_reloaded_from_cache'] or proof['source_tx_reads']:
        raise ValueError('Incomplete lawful lag-filter fit')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=parent.STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both datasets must freeze before independent CPU source truth')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = parent.gain.validation.source_truth(project, side, ids, rx)
        ref, other = (prediction[:, MODES.index(name)] == truth for name in ('full','other'))
        controls = ('full', 'half_strength_merge', 'matched', 'paired_wave')
        comparisons, coverage = {}, {}
        for candidate in READOUTS:
            modes = (*controls, 'lag_off', candidate) if candidate == 'lag_filter' else (*controls, candidate)
            summary = summarize(prediction[:,[MODES.index(x) for x in modes]], truth, rx, days, modes,
                                draws=2000, seed=EVAL_SEED)
            comparisons[candidate] = dict(scores=summary, passes=parent.gain.replication.panel.parent.stage.qualifies(summary))
            coverage[candidate] = parent.gain.counts(ref, other, (prediction[:,MODES.index(candidate)] == truth)[:,None])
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
            raise ValueError('Missing independent lag-filter source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {arm:{k:v['comparisons'][arm]['passes'] for k,v in results.items()} for arm in READOUTS}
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
