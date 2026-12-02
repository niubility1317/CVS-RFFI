"""Fit a center-blind IQ restoration branch on authorized source U and score source V."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as archive
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_blind_innovation import BlindInnovationFusion, InnovationContext, neighbor_average, shifted_context
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-blind-innovation-source-s2026122351-r01'
MODULE = 'experiments.pamf_lora_main.unified_blind_innovation_source'
STATUS = 'SOURCE_PRACTICAL_BLIND_INNOVATION'
SEED, PREDICTOR_STEPS, FUSION_STEPS = 2026122351, 240, 360
STEPS = PREDICTOR_STEPS + FUSION_STEPS
PREDICTOR_LR, FUSION_LR = .0008, .0005
GPUS = {'lora': 3, 'wisig': 1}
BATCH = {'lora': 4, 'wisig': 16}
READOUTS = ('blind_radial', 'blind_complex')
recent, lag, stage, route, read, write = archive.recent, archive.lag, archive.stage, archive.route, archive.read, archive.write
MODES = (*recent.MODES, *READOUTS)


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable source blind-innovation run')
    return rt, project, root


@torch.no_grad()
def smoke(side, wrapper, model, frame, teacher, base):
    sample = FusionInput(*(wave[:stage.BATCH[side]] for wave in frame))
    raw = sample.received
    native = raw if side == 'lora' else pair(raw)
    expected = model(*sample)
    actual = wrapper(native)
    if actual.shape != native.shape or actual.dtype != native.dtype:
        raise ValueError('Neighbor prediction changed native IQ')
    torch.testing.assert_close(actual, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(sample.reference), base[:len(raw)], rtol=1.e-5, atol=1.e-5)
    middle = raw.shape[-1]//2
    changed = raw.clone()
    changed[:, middle] += 2. + 3.j
    torch.testing.assert_close(model.predictor(raw)[:, middle], model.predictor(changed)[:, middle], rtol=0., atol=0.)
    print('BLIND_INNOVATION_SOURCE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def contexts(model, frames, batch):
    rows = []
    for frame in frames:
        parts = [model.prepare(*part) for part in zip(*(x.split(batch) for x in frame), strict=True)]
        rows.append(InnovationContext(*(torch.cat(field) for field in zip(*parts, strict=True))))
    return tuple(rows)


def select_context(cache, rows):
    return InnovationContext(*(torch.cat([part[idx] for part,idx in zip(field,rows,strict=True)])
                               for field in zip(*cache,strict=True)))


@torch.no_grad()
def audit(model, frames, cache, held, labels, confidence, base, teacher, batch):
    prediction_errors, neighbor_errors = [], []
    repaired = dict.fromkeys(READOUTS, 0)
    harmed = repaired.copy()
    joint_repairs = repaired.copy()
    trusted_cases = 0
    for ids in held.split(batch):
        raw = torch.cat(tuple(frame.received[ids] for frame in frames[:2]))
        scale = rms(raw)
        prediction_errors.append(((model.predictor(raw)-raw)/scale).abs().square().mean(-1))
        near = neighbor_average(shifted_context(raw))
        neighbor_errors.append(((near-raw)/scale).abs().square().mean(-1))
        y, trusted = labels[ids].repeat(2), confidence[ids].repeat(2) >= .80
        strong = base[:,ids].argmax(-1).reshape(-1) == y
        other = teacher(torch.cat(tuple(frame.alternate[ids] for frame in frames[:2]))).argmax(1) == y
        trusted_cases += int(trusted.sum())
        for name,wave in zip(READOUTS,model.render(select_context(cache[:2],(ids,ids))),strict=True):
            hits = teacher(wave).argmax(1) == y
            repaired[name] += int((~strong & hits & trusted).sum())
            harmed[name] += int((strong & ~hits & trusted).sum())
            joint_repairs[name] += int((~strong & ~other & hits & trusted).sum())
    before = float(torch.cat(neighbor_errors).mean())
    after = float(torch.cat(prediction_errors).mean())
    return dict(observed_neighbor_mse=before, observed_predictor_mse=after,
        trusted_cases=trusted_cases, repaired=repaired, harmed=harmed, both_branch_miss_repairs=joint_repairs)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root'])/side
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    base, labels, confidence, _, low = guide
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    model = BlindInnovationFusion().cuda()
    wrapper.fusion = model
    smoke(side, wrapper, model, frames[0], teacher, base[0])
    order = torch.tensor(np.random.default_rng(SEED).permutation(len(labels)).tolist(), device=labels.device)
    held, train = order.split((len(order)//5, len(order)-len(order)//5))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('Expected the registered Clean source order')
    clean_train = (~torch.isin(clean_positions, held)).nonzero().flatten()
    optimizer = route.joint.optimizer
    device, batch = labels.device, BATCH[side]

    def predictor_loss(rows):
        raw = torch.cat(tuple(frame.received[train[rows]] for frame in frames[:2]))
        residual = (model.predictor(raw)-raw) / rms(raw)
        return (residual.abs().square()+.015**2).sqrt().mean()

    started = time.monotonic()
    optimizer.train_steps(model.predictor, predictor_loss, device, size=len(train), batch=batch,
        steps=PREDICTOR_STEPS, seed=SEED, lr=PREDICTOR_LR, label='blind-neighbor-predictor', dataset=side)
    torch.cuda.synchronize()
    predictor_time = time.monotonic() - started
    model.predictor.eval().requires_grad_(False)
    started = time.monotonic()
    cached = contexts(model, frames, stage.BATCH[side])
    torch.cuda.synchronize()
    context_time = time.monotonic() - started
    failed = (base[:,train].argmax(-1) != labels[train]) & (confidence[train] >= .80)
    draw = failure_sampler(np.asarray(failed.any(0).cpu().tolist(),dtype=bool))

    def fusion_loss(rows):
        ids = train[rows]
        keep = clean_train[rows % len(clean_train)]
        n = len(rows)
        context = select_context(cached, (ids, ids, keep))
        waves = model.render(context)
        practical, clean = zip(*(wave.split((2*n,n)) for wave in waves),strict=True)
        scores = teacher(torch.cat(practical)).unflatten(0,(len(READOUTS),2,n))
        terms = [repair_and_group_keep(logit, base[:,ids], labels[ids], confidence[ids], low[:,ids],
                 wave.unflatten(0,(2,n)), context.reference[:2*n].unflatten(0,(2,n)), quiet, context.reference[-n:])
                 for logit,wave,quiet in zip(scores,practical,clean,strict=True)]
        return torch.stack([repair + .80*preserve for repair,preserve in terms]).mean()

    started = time.monotonic()
    optimizer.train_steps(model.dose, fusion_loss, device, size=len(train), batch=batch, steps=FUSION_STEPS,
        seed=SEED, lr=FUSION_LR, label='blind-innovation-fusion', dataset=side, sample_indices=draw)
    torch.cuda.synchronize()
    fusion_time = time.monotonic() - started
    model.eval().requires_grad_(False)
    held_record = audit(model, frames, cached, held, labels, confidence, base, teacher, stage.BATCH[side])
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, seed=SEED, steps=STEPS,
        predictor_steps=PREDICTOR_STEPS, fusion_steps=FUSION_STEPS, fit_packets=len(labels), train_packets=len(train),
        held_packets=len(held), reference=route.CONTROLS[side], native_smoke=True, holdout=held_record,
        parameters=sum(p.numel() for p in model.parameters()), predictor_seconds=predictor_time,
        fusion_seconds=fusion_time, context_seconds=context_time, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.state_dict()),stream)
    write(folder/'fit.json',proof)
    print('BLIND_INNOVATION_SOURCE_FIT',side,'COMPLETE',flush=True)
    return model


def fit_frozen(folder, side, code):
    proof = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,source_role='U_s',
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,steps=STEPS,fit_packets=stage.cache.FIT_COUNT,
        predictor_steps=PREDICTOR_STEPS,fusion_steps=FUSION_STEPS,reference=route.CONTROLS[side],
        native_smoke=True,real_cache_replay=True)
    if any(proof.get(k)!=value for k,value in expected.items()):
        raise ValueError('Expected frozen neighbor prediction and fusion weights')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for blind neighbor prediction')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected the registered source U cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed, teacher = route.load_model(project,side,'cuda'), route.joint.source_teacher(rt,side)
    anchor = stage.matched.stage.load_anchor(project,side)
    folder = root/side
    model = fit(rt,side,source,ids,spawn,fixed,anchor,teacher)
    fit_frozen(folder,side,rt['code_commit'])
    prior = project/'runs'/recent.RUN
    if read(prior/'state.json')['status'] != f'{recent.STATUS}_SCORED':
        raise ValueError('Expected the completed historical source predictions')
    controls = recent.frozen(prior,side,archive.RECENT_COMMIT)
    predict_cached(rt,project,folder,side,model,teacher,controls,recent.MODES,READOUTS,
        reference_run=recent.RUN,case_log='BLIND_INNOVATION_SOURCE_CASE')


def frozen(root,side,code):
    fit_frozen(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def coverage(predictions, truth, receivers):
    hits = predictions == truth
    fixed = ('full','other','half_strength_merge')
    columns = [MODES.index(name) for name in fixed]
    missed = ~hits[:,columns].any(1)
    def count(mask):
        out = {'prior_common_miss': missed[:,mask].sum(-1).tolist()}
        for name in READOUTS:
            corrected = missed & hits[:,MODES.index(name)]
            out[name] = corrected[:,mask].sum(-1).tolist()
        return out
    return dict(reference_modes=list(fixed),views=list(stage.VIEWS),all=count(np.ones(len(truth),dtype=bool)),
        by_receiver={str(rx):count(receivers==rx) for rx in np.unique(receivers)})


def score(runtime):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Independent source scoring requires both complete blind matrices')
    complete = {side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,_) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons = {}
        for i,name in enumerate(READOUTS):
            modes = ('full','other','half_strength_merge',*READOUTS[:i+1])
            columns = [MODES.index(mode) for mode in modes]
            result = summarize(predictions[:,columns],truth,rx,days,modes,draws=2000,seed=SEED)
            comparisons[name] = dict(scores=result,passes=archive.archive.panel.parent.stage.qualifies(result))
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            target_reads=0,comparisons=comparisons,coverage=coverage(predictions,truth,rx)))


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
        if any(x['status']!=f'{STATUS}_SCORED' or not x['truth_last'] for x in scores.values()):
            raise ValueError('Missing independent blind-innovation scores')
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
