"""Exchange R07 heads and the first prior on a fixed, previously scored panel."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path, PurePosixPath
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read,write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_r07_input as method
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as parent
from experiments.pamf_lora_main.dura_real_gain_cue_fit import PREDICT_BATCH
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE,LORA_ACTION,LORA_GAIN,as_complex
from experiments.pamf_lora_main.dura_real_gain_matched_diagnosis import dispatch
from experiments.pamf_lora_main.w24_native_dura import capture_scale
from experiments.pamf_restoration.models import pair


RUNS={'lora':'20261130-phase1-lora-r07-swap-diagnosis-s2026115617-r01',
      'wisig':'20261130-phase1-wisig-r07-swap-diagnosis-s2026115629-r01'}
SWAPS=('original_parts','r07_heads','first_prior','r07_and_first','variance_only','geometry_only')
ARMS=(*SWAPS,'original_anchor','full_gain')
POLICY=dict(receivers=parent.RECEIVERS,counts=parent.COUNTS,seeds=parent.SEEDS)


def estimators(original,checkpoint):
    def copied(point,global_head):
        model=deepcopy(original)
        model.core.out.load_state_dict(point,strict=True)
        model.global_head.load_state_dict(global_head,strict=True)
        return model.eval().requires_grad_(False)

    old_point=original.core.out.state_dict()
    old_global=original.global_head.state_dict()
    new_point,new_global=checkpoint['point'],checkpoint['global_action']
    geometry={k:torch.cat((new_global[k][:-1],old_global[k][-1:]),dim=0) for k in old_global}
    variance={k:torch.cat((old_global[k][:-1],new_global[k][-1:]),dim=0) for k in old_global}
    return original,copied(new_point,new_global),copied(old_point,variance),copied(new_point,geometry)


def bind_swaps(sensor,priors,gain,checkpoint):
    old,new,variance,geometry=estimators(sensor.estimator,checkpoint)
    first=deepcopy(priors[0])
    first.load_state_dict(checkpoint['first'],strict=True)
    original_priors=tuple(priors)
    learned_priors=(first,*original_priors[1:])

    def restore(estimator,stage_priors):
        parts=SimpleNamespace(coarse=sensor.coarse,estimator=estimator)
        return partial(method.recover,parts,stage_priors,gain,use_gain=False)

    paths=((old,original_priors),(new,original_priors),(old,learned_priors),(new,learned_priors),
           (variance,original_priors),(geometry,original_priors))
    return tuple(restore(*entry) for entry in paths)


def marker(dataset,panel):
    return dict(status='PREDICTIONS_FROZEN',dataset=dataset,receiver=panel['receiver'],
                count=parent.COUNTS[dataset],views=list(screen.VIEWS),arms=list(ARMS),
                reference=parent.RUNS[dataset],diagnostic_only=True,previously_scored_panel=True,
                target_truth_read=False,target_fitting=False)


def validate(dataset,values):
    keys={f'{arm}__{view}' for arm in ARMS for view in screen.VIEWS}
    classes=10 if dataset=='lora' else 6
    if set(values)!=keys or any(x.shape!=(parent.COUNTS[dataset],) or x.dtype!=np.int16 or
                                ((x<0)|(x>=classes)).any() for x in values.values()):
        raise ValueError('All registered swap predictions must be complete')


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset=rt['dataset']
    root=Path(rt['run_root'])
    archived=Path(rt['project'])/'runs'/parent.RUNS[dataset]
    panel,history=screen.frozen(archived,dataset,**POLICY)
    parent.mechanism_readouts(history,dataset)
    proof=read(archived/'fit.json')
    checkpoint=torch.load(archived/'model.pt',weights_only=True,map_location=DEVICE)
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in parent.expected(dataset).items()):
        raise ValueError('Expected the archived source-only R07 study')
    joint,source,allowed,reader,original,sensor,priors,gain,legacy=parent.inference_parts(rt,checkpoint)
    paths=bind_swaps(sensor,priors,gain,checkpoint)
    write(root/'panel.json',panel)

    def compare(raw):
        wave=as_complex(raw)
        native_anchor=None if legacy is None else legacy(wave)
        observed=wave if legacy is None else wave/capture_scale(wave)
        coarse=sensor.coarse(pair(observed))
        anchor=None if legacy is None else lambda _:native_anchor
        results=[restore(wave,legacy=anchor,coarse=coarse) for restore in paths]
        restored=[r.waveform for r in results]
        if not bool(torch.stack([torch.isfinite(w).all() for w in restored]).all()):
            raise FloatingPointError('Swap outputs must be finite')
        if legacy is not None:
            labels=reader(torch.cat((*restored,native_anchor))).reshape(len(paths)+1,len(wave))
        else:
            labels=np.stack([reader(w) for w in restored])
        variances=np.array(torch.stack([r.variance for r in results],dim=1).tolist())
        return labels,variances

    source_iq=source[allowed[:2]]
    labels,variance=compare(source_iq)
    if labels.shape[-1]!=2:
        raise ValueError('Real source-only routed head smoke failed')
    if not (np.array_equal(variance[:,0],variance[:,2]) and np.array_equal(variance[:,0],variance[:,5])
            and np.array_equal(variance[:,1],variance[:,3]) and np.array_equal(variance[:,1],variance[:,4])):
        raise ValueError('Variance/output geometry swap changed the wrong R07 path')
    if original is not None and not np.array_equal(labels[0],reader(original(as_complex(source_iq)))):
        raise ValueError('Original-parts WiSig source must replay frozen R17')
    print('R07_SWAP_SOURCE_NO_QUERY_PASS',dataset,flush=True)
    batch=PREDICT_BATCH[dataset]
    if dataset=='lora':
        views=screen.lora_observations(rt,panel,joint,batch_size=batch)
    else:
        views=((v,(x[i:i+batch] for i in range(0,len(x),batch))) for v,x in screen.wisig_observations(rt,panel))
    started=monotonic()
    output,statistics={},{}
    for view,batches in views:
        vectors,variance=zip(*(compare(raw) for raw in batches),strict=True)
        labels=np.concatenate(vectors,axis=1)
        anchor=labels[-1] if dataset=='lora' else labels[0]
        if not np.array_equal(history[f'anchor_{view}'],anchor):
            raise ValueError('Original archive anchor did not replay on the same physical rows')
        if not np.array_equal(history[f'no_coarse_gain_{view}'],labels[SWAPS.index('r07_and_first')]):
            raise ValueError('The two trained components did not replay the frozen no-coarse-gain output')
        for name,row in zip(SWAPS,labels[:len(SWAPS)],strict=True):
            output[f'{name}__{view}']=row
        output[f'original_anchor__{view}']=history[f'anchor_{view}']
        output[f'full_gain__{view}']=history[view]
        ratios=np.concatenate(variance,axis=0)/SCALE**2
        if not np.isfinite(ratios).all() or (ratios<=0).any():
            raise ValueError('Expected valid positive R07 variance')
        statistics[view]={name:dict(median=float(np.median(ratios[:,i])),p90=float(np.quantile(ratios[:,i],.9)))
                          for i,name in enumerate(SWAPS)}
        print('R07_SWAP_VIEW_COMPLETE',dataset,view,ratios.shape[0],flush=True)
    validate(dataset,output)
    with (root/'screen.npz').open('xb') as out:
        np.savez(out,**output)
    write(root/'technical.json',dict(screen_seconds=monotonic()-started,variance_over_prior_scale_squared=statistics,
                                     verified_archived_part_comparisons=2*len(screen.VIEWS),
                                     peak_cuda_bytes=torch.cuda.max_memory_allocated()))
    write(root/'screen-frozen.json',marker(dataset,panel))


def frozen(root,dataset):
    panel=read(root/'panel.json')
    required=dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,count=parent.COUNTS[dataset],
                  receiver=parent.RECEIVERS[dataset],seed=parent.SEEDS[dataset],historic_exposure=True)
    if any(panel.get(k)!=v for k,v in required.items()) or read(root/'screen-frozen.json')!=marker(dataset,panel):
        raise ValueError('Expected complete readouts on the previously fixed panel in both views')
    with np.load(root/'screen.npz',allow_pickle=False) as saved:
        values={k:saved[k].copy() for k in saved.files}
    validate(dataset,values)
    return panel,values


def summary(dataset,predictions,truth,*,receiver,seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    predictions['r07_and_first']=predictions.pop('candidate')
    comparisons=(('r07_heads','original_parts'),('first_prior','original_parts'),
                 ('r07_and_first','original_parts'),('r07_and_first','r07_heads'),
                 ('r07_and_first','first_prior'),('variance_only','original_parts'),
                 ('geometry_only','original_parts'),('full_gain','r07_and_first'),
                 ('original_parts','original_anchor'),('r07_and_first','dura'),
                 ('r07_and_first','real_gain'))
    results={}
    for name,ref in comparisons:
        stats={v:paired(predictions[name][v],predictions[ref][v],truth,seed) for v in screen.VIEWS}
        for value in stats.values():
            del value['passes']
        results[f'{name}__vs__{ref}']=stats
    draws=np.random.default_rng(seed+8).integers(0,len(truth),size=(2000,len(truth)))
    interaction={}
    for view in screen.VIEWS:
        base,action,prior,both=((predictions[k][view]==truth).astype(np.int8) for k in SWAPS[:4])
        difference=both-action-prior+base
        interaction[view]=dict(net_correct_count=int(difference.sum()),pp=float(100*difference.mean()),
                               ci95_pp=(100*np.quantile(difference[draws].mean(1),(.025,.975))).tolist())
    return dict(status='MATCHED_R07_SWAP_SCORED',dataset=dataset,receiver=receiver,count=len(truth),truth_last=True,
                diagnostic_only=True,previously_scored_panel=True,paired=results,action_prior_interaction=interaction,
                accuracy_percent={k:{v:100*float((x==truth).mean()) for v,x in values.items()}
                                  for k,values in predictions.items()})


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora,score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('Independent CPU scoring requires a new output')
    dataset=args.dataset
    panel,values=frozen(args.screen,dataset)
    frozen(args.other_screen,'wisig' if dataset=='lora' else 'lora')
    waves={name:{v:values[f'{name}__{v}'] for v in screen.VIEWS} for name in ARMS}
    scorer=score_lora if dataset=='lora' else score_wisig
    write(args.output,scorer(args,panel,waves.pop('r07_and_first'),additional=waves,summarize=summary))
    print('MATCHED_R07_SWAP_SCORED',dataset,args.output,flush=True)


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        deps=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',releases/f'{TRAIN_RUN}-release']
        extra=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        deps=source_paths(project)[1:]+[runs/screen.REFERENCE]
        extra=('tools/r17_activation_factorization.py',)
    name=RUNS[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),run_root=str(runs/name),
              release_root=str(releases/f'{name}-release'),external_releases=list(map(str,(*deps,runs/parent.RUNS[dataset]))))
    release(repo,output,rt,ssh_config,archive_extras=extra)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='action',required=True)
    for name in ('dispatch','predict'):
        subs.add_parser(name).add_argument('runtime',type=Path)
    pub,truth=subs.add_parser('publish'),subs.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    for command in (pub,truth):
        command.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=p.parse_args()
    if args.action=='score':
        score(args)
    elif args.action=='publish':
        publish(args.repo,args.output,args.context,args.ssh_config,args.dataset)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected retrospective R07 swap experiment')
        if args.action=='dispatch':
            dispatch(args.runtime,rt,runner=__spec__.name)
        else:
            predict(rt)
