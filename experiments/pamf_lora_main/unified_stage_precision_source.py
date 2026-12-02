"""Calibrate local precision from lawful source pairs and isolate its stage position."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as archive
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_stage_precision import (
    NativeStagePrecision, observed_error_target, precision_features,
)
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-stage-precision-source-s2026122371-r01'
MODULE = 'experiments.pamf_lora_main.unified_stage_precision_source'
STATUS = 'SOURCE_PRACTICAL_STAGE_PRECISION'
SEED, STEPS, LR, FIT_BATCH = 2026122371, 300, .0007, 96
GPUS = {'lora': 0, 'wisig': 1}
READOUTS = ('precision_first_map', 'precision_last_map')
recent, lag, stage, route, read, write = archive.recent, archive.lag, archive.stage, archive.route, archive.read, archive.write
MODES = (*recent.MODES, *READOUTS)


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable source stage precision run')
    return rt, project, root


def precision_loss(weights, target):
    return (weights*target - weights.log()).mean()


@torch.no_grad()
def verify_native(model, side, teacher, clean, raw, clean_logits, raw_logits, frame):
    width = stage.BATCH[side]
    clean, raw = clean[:width], raw[:width]
    torch.testing.assert_close(teacher(torch.cat((clean,raw))), torch.cat((clean_logits[:width],raw_logits[:width])),
        rtol=1.e-5, atol=1.e-5)
    native = raw if side == 'lora' else pair(raw)
    reference, alternate = frame.reference[:width], frame.alternate[:width]
    first, last, valid = model.cached_readouts(raw, reference, alternate)
    direct = model(native)
    if not bool(valid) or direct.shape != native.shape or direct.dtype != native.dtype:
        raise ValueError('Expected finite original native IQ interfaces')
    torch.testing.assert_close(first,reference,rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(last,reference,rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(direct,reference if side=='lora' else pair(reference),rtol=1.e-5,atol=1.e-6)
    print('STAGE_PRECISION_SOURCE_SMOKE',side,'PASS',flush=True)


@torch.no_grad()
def observations(model, frames, clean, batch):
    features, targets = [], []
    for case, cached in enumerate(frames):
        local = torch.where(model.physical_reference, cached.alternate, cached.reference)
        inputs = (cached.received, local, clean if case<2 else clean[::5])
        case_features, case_targets = [], []
        for raw, generator, target in zip(*(x.split(batch) for x in inputs), strict=True):
            frame, measurement = model.context(raw)
            case_features.append(precision_features(frame,measurement,generator))
            if case<2:
                case_targets.append(observed_error_target(measurement,target))
        features.append(torch.cat(case_features))
        if case<2:
            targets.append(torch.cat(case_targets))
    return torch.stack(features[:2]), torch.stack(targets), features[-1]


def fit(rt, project, folder, side, ids, fixed, anchor, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    path = project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt'
    contract = lag.cache_contract(side,fit_ids,rt['frozen_sources'])
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt,side,fit_ids,'cuda')
    frames, _, cache_seconds = lag.load_cache(path,contract,'cuda')
    torch.testing.assert_close(frames[0].received[:1],raw[:1],rtol=0,atol=0)
    torch.testing.assert_close(frames[-1].received,clean[::5],rtol=0,atol=0)
    model = NativeStagePrecision(fixed,anchor).cuda()
    verify_native(model,side,teacher,clean,raw,clean_logits,raw_logits,frames[0])
    started = time.monotonic()
    evidence, targets, clean_features = observations(model,frames,clean,stage.BATCH[side])
    if not bool(evidence.isfinite().all() & targets.isfinite().all() & clean_features.isfinite().all()):
        raise FloatingPointError('Invalid paired source measurement evidence')
    torch.cuda.synchronize()
    prepare_seconds = time.monotonic()-started
    device, count = evidence.device, len(fit_ids)
    order = torch.tensor(np.random.default_rng(SEED).permutation(count).tolist(),device=device)
    held, train = order.split((count//5,count-count//5))
    clean_ids = torch.arange(0,count,5,device=device)
    clean_train = (~torch.isin(clean_ids,held)).nonzero().flatten()
    clean_held = torch.isin(clean_ids,held)

    def objective(rows):
        index = train[rows]
        paired = model.precision(evidence[:,index].flatten(0,1))
        expected = targets[:,index].flatten(0,1)
        quiet = model.precision(clean_features[clean_train[rows % len(clean_train)]])
        return precision_loss(paired,expected) + .35*(quiet-1.).square().mean()

    started = time.monotonic()
    route.joint.optimizer.train_steps(model.precision,objective,device,size=len(train),batch=FIT_BATCH,
        steps=STEPS,seed=SEED,lr=LR,label='stage-observation-precision',dataset=side)
    torch.cuda.synchronize()
    training_seconds = time.monotonic()-started
    model.eval().requires_grad_(False)
    with torch.no_grad():
        target = targets[:,held].flatten(0,1)
        weights = model.precision(evidence[:,held].flatten(0,1))
        quiet = model.precision(clean_features[clean_held])
        torch.testing.assert_close(weights.mean(-1),torch.ones_like(weights[:,0]),rtol=0,atol=2.e-7)
        if not bool((weights >= .5).all() & (weights <= 1.5).all()):
            raise ValueError('Fitted observation precision violates the same observation budget')
        held_metrics = dict(uniform_loss=float(target.mean()), fitted_loss=float(precision_loss(weights,target)),
            practical_mean_abs_shift=float((weights-1.).abs().mean()),
            clean_mean_abs_shift=float((quiet-1.).abs().mean()))
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,steps=STEPS,fit_packets=count,
        train_packets=len(train),held_packets=len(held), parameters=sum(p.numel() for p in model.precision.parameters()),
        native_smoke=True,holdout=held_metrics,source_cache_load_seconds=cache_seconds,
        prepare_seconds=prepare_seconds,training_seconds=training_seconds)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.precision.state_dict()),stream)
    write(folder/'fit.json',proof)
    print('STAGE_PRECISION_SOURCE_FIT',side,held_metrics['fitted_loss'],flush=True)
    return model


def frozen_fit(folder, side, code):
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,source_role='U_s',
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,steps=STEPS,fit_packets=stage.cache.FIT_COUNT,
        native_smoke=True)
    proof = read(folder/'fit.json')
    if any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected the frozen source-only observation precision map')


def validate_cached(value, device=None, shape=None):
    if value.dtype != torch.complex64 or value.ndim != 3 or value.shape[0] != 3 or value.shape[1] < 1 or value.shape[2] not in (256,8192):
        raise ValueError('Expected native complex observations and matching two reference branches')
    if device is not None and value.device != device:
        raise ValueError('Expected the captured GPU')
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError('Expected the captured native shape')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for stage precision')
    numerical_policy()
    torch.manual_seed(SEED)
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed = route.load_model(project,side,'cuda')
    teacher = route.joint.source_teacher(rt,side,differentiable=False)
    anchor = stage.matched.stage.load_anchor(project,side)
    folder = root/side
    model = fit(rt,project,folder,side,ids,fixed,anchor,teacher)
    frozen_fit(folder,side,rt['code_commit'])
    graph = GraphCache(lambda inputs:model.cached_readouts(*inputs.unbind(0)),validator=validate_cached)

    def readouts(received, reference, alternate):
        first,last,valid = graph(torch.stack((received,reference,alternate)))
        if not bool(valid):
            raise FloatingPointError('Invalid native stage precision replay')
        return first,last

    prior = project/'runs'/recent.RUN
    if read(prior/'state.json')['status'] != f'{recent.STATUS}_SCORED':
        raise ValueError('Expected finished source V controls')
    controls = recent.frozen(prior,side,archive.RECENT_COMMIT)
    predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,
        recent.MODES,READOUTS,reference_run=recent.RUN,case_log='STAGE_PRECISION_SOURCE_CASE')


def frozen(root,side,code):
    frozen_fit(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both frozen source matrices are required before reading source V truth')
    decisions = {side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,_) in decisions.items():
        truth = lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons = {}
        for index,name in enumerate(READOUTS):
            modes = ('full','other','half_strength_merge',*READOUTS[:index+1])
            cols = [MODES.index(key) for key in modes]
            result = summarize(predictions[:,cols],truth,rx,days,modes,draws=2000,seed=SEED)
            comparisons[name] = dict(scores=result,passes=archive.archive.panel.parent.stage.qualifies(result))
        prior_hits = (predictions[:,[MODES.index(name) for name in ('full','other','half_strength_merge')]] ==
                      truth[None,None,:]).any(1)
        coverage = {'common_miss':(~prior_hits).sum(1).tolist()}
        for name in READOUTS:
            coverage[name] = ((~prior_hits) & (predictions[:,MODES.index(name)]==truth)).sum(1).tolist()
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            target_reads=0,comparisons=comparisons,coverage=coverage,views=list(stage.VIEWS)))


def dispatch(runtime):
    rt,_,root = spec(runtime)
    route.joint.window_screen.run_workers(runtime,run=RUN,module=MODULE,gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root,side,rt['code_commit'])
        atomic(root/'state.json',dict(status=f'{STATUS}_FROZEN',target_reads=0))
        with (root/'score.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)],check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        scores = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(v['status']!=f'{STATUS}_SCORED' or not v['truth_last'] for v in scores.values()):
            raise ValueError('Missing independent stage precision scores')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes = {name:{side:r['comparisons'][name]['passes'] for side,r in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',truth_last=True,target_reads=0,passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
