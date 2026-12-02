"""Fit the shared final IQ correction using lawful source pairs and frozen readers."""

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
from experiments.pamf_lora_main import unified_first_prior_fusion_source as previous
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as archive
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT, ReceiverLowUrbanKeep
from experiments.pamf_lora_main.unified_final_residual_fusion import FinalFusionContext, NativeFinalResidualFusion, RMS_LIMIT
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-final-residual-source-s2026122391-r01'
MODULE = 'experiments.pamf_lora_main.unified_final_residual_fusion_source'
STATUS = 'SOURCE_PRACTICAL_FINAL_RESIDUAL'
PREVIOUS_COMMIT = '125ba4b11ae7030ed3f4a2a091843194e33ce094'
SEED,STEPS,LR = 2026122391,480,.00065
GPUS = {'lora':7,'wisig':1}
FIT_BATCH = {'lora':4,'wisig':16}
TRUST = .80
READOUTS = ('final_radial','final_complex')
lag,stage,route,read,write = archive.lag,archive.stage,archive.route,archive.read,archive.write
MODES = (*previous.MODES,*READOUTS)


def spec(runtime):
    rt=read(runtime)
    project,root=Path(rt['project']),Path(rt['run_root'])
    if rt['run_id']!=RUN or root!=project/'runs'/RUN:
        raise ValueError('Expected the immutable final native correction run')
    return rt,project,root


@torch.no_grad()
def smoke(side,model,frame,teacher,reference_logits):
    width=stage.BATCH[side]
    raw,reference,alternate=(x[:width] for x in frame)
    native=raw if side=='lora' else pair(raw)
    radial,fused,valid=model.cached_readouts(raw,reference,alternate)
    output=model(native)
    torch.testing.assert_close(radial,reference,rtol=0,atol=0)
    torch.testing.assert_close(fused,reference,rtol=0,atol=0)
    if not bool(valid) or output.dtype!=native.dtype or output.shape!=native.shape:
        raise ValueError('Invalid final correction original native interface')
    torch.testing.assert_close(output,reference if side=='lora' else pair(reference),rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(teacher(reference),reference_logits[:width],rtol=1.e-5,atol=1.e-5)
    print('FINAL_RESIDUAL_SOURCE_SMOKE',side,'PASS',flush=True)


@torch.no_grad()
def prepare(model, frames, teacher, batch):
    contexts,stage_logits=[],[]
    for view,frame in enumerate(frames):
        pieces,logits=[],[]
        for block in zip(*(x.split(batch) for x in frame),strict=True):
            context,valid=model.context(*block)
            if not bool(valid & context.features.isfinite().all() & context.basis.isfinite().all()):
                raise FloatingPointError('Invalid lawful staged source context')
            pieces.append(context)
            if view<2:
                logits.append(teacher(context.staged))
        contexts.append(FinalFusionContext(*(torch.cat(field) for field in zip(*pieces,strict=True))))
        if view<2:
            stage_logits.append(torch.cat(logits))
    return tuple(contexts),torch.stack(stage_logits)


def select_context(contexts, indices):
    return FinalFusionContext(*(torch.cat([value[idx] for value,idx in zip(field,indices,strict=True)])
                                for field in zip(*contexts,strict=True)))


def choose_better_endpoint(strong,half,labels):
    strong_hit=strong.argmax(-1)==labels
    half_hit=half.argmax(-1)==labels
    repeated=labels.expand(strong.shape[:2]).flatten()
    gap=(smooth_margin(half.flatten(0,1),repeated)-smooth_margin(strong.flatten(0,1),repeated)).reshape(strong_hit.shape)
    return half_hit & (~strong_hit | (gap > 0.))


@torch.no_grad()
def audit(model,contexts,held,base,half,labels,confidence,teacher,batch):
    measures={name:dict(repaired=0,harmed=0,both_miss_repaired=0,safe_endpoint_harmed=0) for name in READOUTS}
    sizes={name:[] for name in READOUTS}
    trusted_cases=0
    for rows in held.split(batch):
        context=select_context(contexts[:2],(rows,rows))
        label=labels[rows].repeat(2)
        trusted=confidence[rows].repeat(2)>=TRUST
        old=base[:,rows].argmax(-1).flatten()==label
        half_hit=half[:,rows].argmax(-1).flatten()==label
        trusted_cases+=int(trusted.sum())
        for name,wave in zip(READOUTS,model.head.render(context),strict=True):
            hit=teacher(wave).argmax(1)==label
            measures[name]['repaired']+=int((~old & hit & trusted).sum())
            measures[name]['harmed']+=int((old & ~hit & trusted).sum())
            measures[name]['both_miss_repaired']+=int((~old & ~half_hit & hit & trusted).sum())
            measures[name]['safe_endpoint_harmed']+=int(((old | half_hit) & ~hit & trusted).sum())
            change=(wave-context.reference).abs().square().mean(-1,keepdim=True).sqrt()/context.scale
            if not bool((change <= RMS_LIMIT+1.e-6).all()):
                raise ValueError('Final native IQ exceeded the registered trust radius')
            sizes[name].append(100.*change.flatten())
    return dict(trusted_views=trusted_cases,counts=measures,
        edit_rms_percent={name:dict(p50=float(torch.cat(items).median()),p95=float(torch.quantile(torch.cat(items),.95)))
                          for name,items in sizes.items()})


def fit(rt,project,side,source,ids,spawn,fixed,anchor,teacher,*,receivers=None):
    folder=Path(rt['run_root'])/side
    frames,guide,timings=lag.prepare(rt,side,source,ids,spawn,fixed,anchor,teacher,folder)
    base,labels,confidence,_,low=guide
    model=NativeFinalResidualFusion(fixed,archive.load_half_stage(project,side,fixed,anchor),anchor).cuda()
    smoke(side,model,frames[0],teacher,base[0])
    order=torch.tensor(np.random.default_rng(SEED).permutation(len(labels)).tolist(),device=labels.device)
    held,train=order.split((len(order)//5,len(order)-len(order)//5))
    original_clean=torch.arange(0,len(labels),5,device=labels.device)
    if len(original_clean)!=len(frames[-1].received):
        raise ValueError('Expected the existing Clean source physical order')
    clean_train=(~torch.isin(original_clean,held)).nonzero().flatten()
    started=time.monotonic()
    contexts,half=prepare(model,frames,teacher,stage.BATCH[side])
    if not bool(half.isfinite().all()):
        raise FloatingPointError('Invalid frozen half-strength source scores')
    use_half=choose_better_endpoint(base,half,labels)
    safety=torch.where(use_half[...,None],half,base)
    affected=((base.argmax(-1)!=labels) | (half.argmax(-1)!=labels)) & (confidence>=TRUST)
    draw=failure_sampler(np.asarray(affected[:,train].any(0).cpu().tolist(),dtype=bool))
    guard=None
    if receivers is not None:
        guard=ReceiverLowUrbanKeep(receivers,train,labels,confidence,low,base,half,seed=SEED+2,trust=TRUST)
    torch.cuda.synchronize()
    setup=time.monotonic()-started

    def objective(rows):
        index=train[rows]
        clean_ids=clean_train[rows%len(clean_train)]
        count=len(rows)
        sample=select_context(contexts,(index,index,clean_ids))
        outputs=model.head.render(sample)
        added,clean=zip(*(x.split((2*count,count)) for x in outputs),strict=True)
        if guard is None:
            logits=teacher(torch.cat(added))
        else:
            guard_rows=guard.draw()
            protected=model.head.render(guard.context(contexts,guard_rows))
            logits,protected_scores=teacher(torch.cat((*added,*protected))).split(
                (len(READOUTS)*2*count,len(READOUTS)*len(guard_rows)))
        logits=logits.unflatten(0,(len(READOUTS),2,count))
        target_wave=torch.where(use_half[:,index].reshape(-1,1),sample.staged[:-count],sample.reference[:-count])
        losses=[repair_and_group_keep(value,safety[:,index],labels[index],confidence[index],low[:,index],
                    wave.unflatten(0,(2,count)),target_wave.unflatten(0,(2,count)),quiet,sample.reference[-count:])
                for value,wave,quiet in zip(logits,added,clean,strict=True)]
        loss=torch.stack([repair+.85*keep for repair,keep in losses]).mean()
        if guard is not None:
            protected_scores=protected_scores.unflatten(0,(len(READOUTS),len(guard_rows)))
            loss=loss+PROTECTION_WEIGHT*guard.loss(protected_scores,guard_rows)
        return loss

    started=time.monotonic()
    route.joint.optimizer.train_steps(model.head,objective,labels.device,size=len(train),batch=FIT_BATCH[side],
        steps=STEPS,seed=SEED,lr=LR,label='native-final-residual',dataset=side,sample_indices=draw)
    torch.cuda.synchronize()
    duration=time.monotonic()-started
    model.eval().requires_grad_(False)
    held_record=audit(model,contexts,held,base,half,labels,confidence,teacher,stage.BATCH[side])
    proof=dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=rt['code_commit'],source_role='U_s',
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,steps=STEPS,fit_packets=len(labels),
        train_packets=len(train),held_packets=len(held),native_smoke=True,half_commit=archive.archive.MERGE_COMMIT,
        rms_limit=RMS_LIMIT,precompute_seconds=setup,training_seconds=duration,
        parameters=sum(p.numel() for p in model.head.parameters()),holdout=held_record,**timings)
    if guard is not None:
        proof['receiver_protection']=dict(weight=PROTECTION_WEIGHT, pools=guard.counts)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.head.state_dict()),stream)
    write(folder/'fit.json',proof)
    print('FINAL_RESIDUAL_SOURCE_FIT',side,'COMPLETE',flush=True)
    return model


def fit_frozen(folder,side,code):
    expected=dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,source_role='U_s',
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,steps=STEPS,fit_packets=stage.cache.FIT_COUNT,
        half_commit=archive.archive.MERGE_COMMIT,native_smoke=True,real_cache_replay=True,rms_limit=RMS_LIMIT)
    actual=read(folder/'fit.json')
    if any(actual.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected complete lawful final correction weights')


def worker(runtime,side):
    rt,project,root=spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(GPUS[side]):
        raise ValueError('Unexpected GPU for final native correction')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected registered source U cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source,ids,spawn=route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed,teacher=route.load_model(project,side,'cuda'),route.joint.source_teacher(rt,side)
    anchor=stage.matched.stage.load_anchor(project,side)
    folder=root/side
    model=fit(rt,project,side,source,ids,spawn,fixed,anchor,teacher)
    fit_frozen(folder,side,rt['code_commit'])
    parent=project/'runs'/previous.RUN
    if read(parent/'state.json')['status']!=f'{previous.STATUS}_SCORED':
        raise ValueError('Expected frozen complete source V controls')
    controls=previous.frozen(parent,side,PREVIOUS_COMMIT)
    predict(rt,project,folder,side,model,teacher,controls,previous.MODES,READOUTS,
            reference_run=previous.RUN,case_log='FINAL_RESIDUAL_SOURCE_CASE')


def predict(rt,project,folder,side,model,teacher,controls,reused,modes,*,reference_run,case_log,
            max_rms_ratio=RMS_LIMIT):
    graph=GraphCache(lambda data:model.cached_readouts(*data.unbind(0)),validator=previous.precision.validate_cached)
    edits=[]

    @torch.no_grad()
    def readouts(received,reference,alternate):
        radial,full,valid=graph(torch.stack((received,reference,alternate)))
        ratios=torch.stack([(x-reference).abs().square().mean(-1).sqrt()/rms(reference).flatten()
                            for x in (radial,full)])
        healthy=valid & ratios.isfinite().all()
        if max_rms_ratio is not None:
            healthy=healthy & (ratios<=max_rms_ratio+1.e-6).all()
        if not bool(healthy):
            raise FloatingPointError('Invalid final native correction replay')
        edits.append(ratios)
        return radial,full

    predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,
        reused,modes,reference_run=reference_run,case_log=case_log)
    ratios=torch.cat(edits,dim=1).reshape(len(modes),len(stage.VIEWS),len(controls[0]))
    levels=torch.tensor([.5,.95,1.],device=ratios.device)
    stats=(100*torch.quantile(ratios,levels,dim=-1)).permute(1,2,0).tolist()
    write(folder/'output-edits.json',dict(dataset=side,count=len(controls[0]),code_commit=rt['code_commit'],
        rms_percent={name:{scene:dict(zip(('p50','p95','maximum'),values,strict=True))
                          for scene,values in zip(stage.VIEWS,measures,strict=True)}
                     for name,measures in zip(modes,stats,strict=True)}))


def frozen(root,side,code):
    fit_frozen(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root=spec(runtime)
    write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,('full','other','half_strength_merge'))


def write_scores(rt,project,root,status,frozen_matrix,modes,readouts,controls,*,diagnostics=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or read(root/'state.json')['status']!=f'{status}_FROZEN':
        raise ValueError('Both frozen source matrices are required before independent source scoring')
    all_predictions={side:frozen_matrix(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,_) in all_predictions.items():
        truth=lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons={}
        for i,name in enumerate(readouts):
            comparison_modes=(*controls,*readouts[:i+1])
            columns=[modes.index(key) for key in comparison_modes]
            result=summarize(predictions[:,columns],truth,rx,days,comparison_modes,draws=2000,seed=SEED)
            comparisons[name]=dict(scores=result,passes=archive.archive.panel.parent.stage.qualifies(result))
        original=(predictions[:,[modes.index(k) for k in ('full','other','half_strength_merge')]]==
                    truth[None,None,:]).any(1)
        coverage={'common_miss':(~original).sum(1).tolist()}
        for name in readouts:
            coverage[name]=((~original)&(predictions[:,modes.index(name)]==truth)).sum(1).tolist()
        summary=dict(status=f'{status}_SCORED',dataset=side,truth_last=True,target_reads=0,
                     comparisons=comparisons,coverage=coverage,views=list(stage.VIEWS))
        if diagnostics is not None:
            summary['diagnostics']=diagnostics(root/side,ids,rx,predictions,truth)
        write(root/side/'source-scores.json',summary)


def dispatch(runtime):
    dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,READOUTS)


def dispatch_run(runtime,load_spec,run,module,status,frozen_matrix,readouts,*,gpus=GPUS):
    rt,_,root=load_spec(runtime)
    route.joint.window_screen.run_workers(runtime,run=run,module=module,gpus=gpus)
    atomic=route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen_matrix(root,side,rt['code_commit'])
        atomic(root/'state.json',dict(status=f'{status}_FROZEN',target_reads=0))
        with (root/'score.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',module,'score',str(runtime)],check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        results={side:read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status']!=f'{status}_SCORED' or not s['truth_last'] for s in results.values()):
            raise ValueError('Missing independent final residual source scores')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{status}_SCORING_FAILED',target_reads=0))
        raise
    passes={name:{side:r['comparisons'][name]['passes'] for side,r in results.items()} for name in readouts}
    atomic(root/'state.json',dict(status=f'{status}_SCORED',truth_last=True,target_reads=0,passes=passes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command=commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
