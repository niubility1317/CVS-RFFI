"""Evaluate measurement-supported first-prior fusion on lawful native source V."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_precision_source as precision
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_first_prior_fusion import NativeFirstPriorFusion, RMS_LIMIT
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-first-prior-fusion-source-s2026122381-r01'
MODULE = 'experiments.pamf_lora_main.unified_first_prior_fusion_source'
STATUS = 'SOURCE_PRACTICAL_FIRST_PRIOR_FUSION'
PRECISION_COMMIT = '66ca440c80dd7fb171648b4c0bc361488c37fa8e'
SEED = 2026122381
GPUS = {'lora':5,'wisig':1}
READOUTS = ('first_prior_uniform','first_prior_precision')
archive, lag, stage, route, read, write = precision.archive, precision.lag, precision.stage, precision.route, precision.read, precision.write
MODES = (*precision.MODES,*READOUTS)


def spec(runtime):
    rt = read(runtime)
    project,root = Path(rt['project']),Path(rt['run_root'])
    if rt['run_id']!=RUN or root!=project/'runs'/RUN:
        raise ValueError('Expected the immutable first-prior source run')
    return rt,project,root


def load_precision(parent,side,model):
    folder = parent/side
    precision.frozen_fit(folder,side,PRECISION_COMMIT)
    fit = read(folder/'fit.json')
    payload = torch.load(str(folder/'head.pt'),map_location='cpu',weights_only=True)
    if payload['proof']!=fit:
        raise ValueError('Expected the frozen lawful source observation precision head')
    model.precision.load_state_dict(payload['weights'],strict=True)


@torch.no_grad()
def smoke(rt, project, side, ids, model, teacher):
    fit_ids,_ = stage.cache.previous.fit_and_used(np.asarray(ids))
    old_cache = project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt'
    contract = lag.cache_contract(side,fit_ids,rt['frozen_sources'])
    original,_,_ = lag.load_cache(old_cache,contract,'cpu')
    clean,raw,clean_logits,raw_logits = stage.cache.load_fit(rt,side,fit_ids,'cuda')
    width = stage.BATCH[side]
    sample = raw[:width]
    torch.testing.assert_close(sample.cpu(),original[0].received[:width],rtol=0,atol=0)
    torch.testing.assert_close(teacher(torch.cat((clean[:width],sample))),
        torch.cat((clean_logits[:width],raw_logits[:width])),rtol=1.e-5,atol=1.e-5)
    reference,alternate = (x[:width].cuda() for x in (original[0].reference,original[0].alternate))
    native = sample if side=='lora' else pair(sample)
    state = model.prepare(sample)
    plain = model.restore(state)
    torch.testing.assert_close(plain,reference,rtol=1.e-5,atol=1.e-6)
    local = reference if model.anchor==1 else alternate
    primary,_ = model.selected_prior(state)
    shifts = model.proposals(state,local)
    if any(not bool((rms(delta)/rms(primary) <= RMS_LIMIT+1.e-6).all()) for delta in shifts):
        raise ValueError('First-prior edit exceeds the fixed bound')
    first,last,valid = model.cached_readouts(sample,reference,alternate)
    deployed = model(native)
    if not bool(valid) or deployed.shape!=native.shape or deployed.dtype!=native.dtype:
        raise ValueError('Expected the original IQ layouts and finite first-prior outputs')
    torch.testing.assert_close(deployed,last if side=='lora' else pair(last),rtol=1.e-5,atol=1.e-6)
    print('FIRST_PRIOR_SOURCE_SMOKE',side,'PASS',flush=True)
    return {name:dict(prior_median_rms_percent=float(100*(rms(delta)/rms(primary)).median()),
                      final_median_rms_percent=float(100*(rms(output-reference)/rms(reference)).median()))
            for name,delta,output in zip(READOUTS,shifts,(first,last),strict=True)}


def worker(runtime,side):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(GPUS[side]):
        raise ValueError('Unexpected GPU for the shared first-prior run')
    numerical_policy()
    _,ids,_ = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed = route.load_model(project,side,'cuda')
    teacher = route.joint.source_teacher(rt,side,differentiable=False)
    parent = project/'runs'/precision.RUN
    state = read(parent/'state.json')
    if state['status']!=f'{precision.STATUS}_SCORED' or not state['truth_last'] or state['target_reads']!=0:
        raise ValueError('Expected the completed source-only precision run')
    model = NativeFirstPriorFusion(fixed,stage.matched.stage.load_anchor(project,side)).cuda()
    load_precision(parent,side,model)
    model.eval().requires_grad_(False)
    observation = smoke(rt,project,side,ids,model,teacher)
    folder = root/side
    write(folder/'fit.json',dict(status=f'{STATUS}_FIXED',dataset=side,code_commit=rt['code_commit'],
        source_role='U_s',fit_packets=0,steps=0,source_truth_reads=0,source_tx_reads=0,source_v_reads=0,target_reads=0,
        native_smoke=True,reference=route.CONTROLS[side],precision_parent_commit=PRECISION_COMMIT,
        max_prior_rms_ratio=RMS_LIMIT,smoke_edit=observation))
    graph = GraphCache(lambda data:model.cached_readouts(*data.unbind(0)),validator=precision.validate_cached)

    def readouts(received,reference,alternate):
        uniform,weighted,valid = graph(torch.stack((received,reference,alternate)))
        if not bool(valid):
            raise FloatingPointError('Invalid captured first-prior fusion')
        return uniform,weighted

    controls = precision.frozen(parent,side,PRECISION_COMMIT)
    predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,
                   precision.MODES,READOUTS,reference_run=precision.RUN,case_log='FIRST_PRIOR_SOURCE_CASE')


def frozen(root,side,code):
    proof = read(root/side/'fit.json')
    expected = dict(status=f'{STATUS}_FIXED',dataset=side,code_commit=code,source_role='U_s',fit_packets=0,steps=0,
                    source_truth_reads=0,source_tx_reads=0,source_v_reads=0,target_reads=0,native_smoke=True,
                    reference=route.CONTROLS[side],precision_parent_commit=PRECISION_COMMIT,
                    max_prior_rms_ratio=RMS_LIMIT)
    if any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected frozen original source priors and action precision')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=0,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or read(root/'state.json')['status']!=f'{STATUS}_FROZEN':
        raise ValueError('Both source V matrices must be frozen before independent scoring')
    all_predictions = {side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,_) in all_predictions.items():
        truth = lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons = {}
        for i,name in enumerate(READOUTS):
            modes = ('full','half_strength_merge',precision.READOUTS[0],*READOUTS[:i+1])
            columns = [MODES.index(key) for key in modes]
            result = summarize(predictions[:,columns],truth,rx,days,modes,draws=2000,seed=SEED)
            comparisons[name] = dict(scores=result,passes=archive.archive.panel.parent.stage.qualifies(result))
        prior_hits=(predictions[:,[MODES.index(k) for k in ('full','other','half_strength_merge')]]==
                    truth[None,None,:]).any(1)
        coverage={'common_miss':(~prior_hits).sum(1).tolist()}
        for name in READOUTS:
            coverage[name]=((~prior_hits)&(predictions[:,MODES.index(name)]==truth)).sum(1).tolist()
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            optimizer_steps=0,target_reads=0,comparisons=comparisons,coverage=coverage,views=list(stage.VIEWS)))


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
        scores={side:read(root/side/'source-scores.json') for side in GPUS}
        if any(v['status']!=f'{STATUS}_SCORED' or not v['truth_last'] for v in scores.values()):
            raise ValueError('Missing independent dual-prior source scoring')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes={name:{side:r['comparisons'][name]['passes'] for side,r in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',truth_last=True,optimizer_steps=0,target_reads=0,passes=passes))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command=commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
