"""Compare frozen gain recipes and physical stages on already scored packets."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_native_conditioning as native
from experiments.pamf_lora_main import dura_real_gain_native_conditioning_run as baseline
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RELEASE, R69_RUN
from experiments.pamf_lora_main.dura_real_gain_wisig_formal_dura import RUN as DURA_CONTROL
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


RUNS = {'lora':'20261130-phase1-lora-matched-gain-diagnosis-s2026115491-r01',
        'wisig':'20261130-phase1-wisig-matched-map-diagnosis-s2026115503-r01'}
GPUS = {'lora':5,'wisig':3}
REFS = baseline.DUAL_RUNS
COUNT = 1200
NAMES = {
    'lora':('single_view','dual_view','native_anchor'),
    'wisig':('r69_coarse','r69_prior1','r69_map1','r69_prior2','r69_map2',
             'r17_coarse','r17_prior1','r17_map1','r17_prior2','r17_map2','r17_prior3','r17_map3'),
}


def source_panel(root, dataset):
    return screen.frozen(root,dataset,receivers=baseline.DUAL_RX,counts=baseline.COUNTS,seeds=baseline.DUAL_SEEDS)


def trace(model, received, *, program=None):
    if program is None:
        coarse,action,variance = model.frozen.estimate(received)
    else:
        coarse = model.frozen.coarse(received)
        action,variance = program.original.estimate(model.frozen.estimator,received,coarse)
    observed,current = complex_iq(received),complex_iq(coarse)
    waves = [current]
    logvar = (variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,received.shape[-1])
    for core in model.prior:
        innovation = action.adjoint(observed-action(current))
        feature = pair(innovation)
        feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        if program is None:
            current = weighted_map(action,observed,prior,variance[:,None].expand_as(observed.real),
                                   steps=2,initial=current)
        else:
            current = program.reused_map(action,prior,current,variance[:,None],innovation)
        waves.extend((prior,current))
    return waves,variance


def marker(dataset, panel):
    return dict(status='PREDICTIONS_FROZEN',dataset=dataset,count=COUNT,receiver=panel['receiver'],
                views=list(screen.VIEWS),modes=list(NAMES[dataset]),target_truth_read=False,
                target_fitting=False,ref=REFS[dataset],previously_scored_panel=True,
                diagnostic_only=True)


def check_output(dataset, values):
    if set(values)!={f'{arm}__{view}' for arm in NAMES[dataset] for view in screen.VIEWS}:
        raise ValueError('Expected every diagnostic readout in both views')
    if any(v.shape!=(COUNT,) or v.dtype!=np.int16 or ((v<0)|(v>=(10 if dataset=='lora' else 6))).any()
           for v in values.values()):
        raise ValueError('Invalid frozen diagnostic predictions')


@torch.no_grad()
def predict_lora(rt, panel, previous):
    from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

    root = Path(rt['project'])/'runs'/baseline.RUNS['lora']
    value = torch.load(root/'model.pt',weights_only=True,map_location=DEVICE)
    proof = read(root/'fit.json')
    if (value['proof']!=proof or any(proof.get(k)!=v for k,v in baseline.proof_fields('lora').items())
            or value['student'] is not None):
        raise ValueError('Expected only the pre-existing fixed single-view gain')
    gain = native.ConditionedRealGain().to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(value['gain'],strict=True)
    joint,_,old,contract,frozen_reader,tracker,legacy,physical = boot(rt)
    reader = lora_classifier(joint,frozen_reader,tracker)
    source = joint.source_role(Path(old['source_root']),contract,'U_s')[0]

    def predict(rows):
        inputs = native.lora_features(legacy.model,physical,as_complex(rows))
        return reader(gain(*inputs)),reader(inputs[0])

    if any(x.shape!=(2,) for x in predict(source[:2])):
        raise ValueError('LoRa checkpoint source-only smoke failed')
    print('SOURCE_NO_QUERY_SMOKE_PASS lora',flush=True)
    output={}
    for view,batches in screen.lora_observations(rt,panel,joint,batch_size=16):
        new,repeated_anchor = map(np.concatenate,zip(*(predict(rows) for rows in batches),strict=True))
        anchor = previous['anchor_'+view]
        if not np.array_equal(repeated_anchor,anchor):
            raise ValueError('The fixed historical native anchor must replay on every LoRa row')
        output.update({f'single_view__{view}':new,f'dual_view__{view}':previous[view],f'native_anchor__{view}':anchor})
        print('MATCHED_GAIN_DIAGNOSTIC_PREDICTED',view,len(new),flush=True)
    return output,{}


def official_vectors(project, panel):
    from experiments.pamf_lora_main.dura_real_gain_formal_score import validate_frozen

    runs=project/'runs'
    root=runs/DURA_CONTROL
    validate_frozen(root,168000)
    ids=np.load(runs/screen.REFERENCE/'physical_ids.npy',allow_pickle=False)
    if not np.array_equal(ids,np.load(root/'physical_ids.npy',allow_pickle=False)):
        raise ValueError('Expected matching formal DURA control IDs')
    rows=panel['reference_indices']
    if ids[rows].tolist()!=panel['physical_ids']:
        raise ValueError('Expected exact registered diagnostic rows')
    return {v:np.load(root/f'{v}.prediction.npy',mmap_mode='r',allow_pickle=False)[1,rows] for v in screen.VIEWS}


@torch.no_grad()
def predict_wisig(rt, panel, previous):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura

    project=Path(rt['project'])
    pipeline=load_dura(project)
    from experiments.pamf_stage2_inference import program

    r69=pipeline.pipeline.model
    source,allowed,original,physical,reader=wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    r17=physical.r17.eval().requires_grad_(False)
    prior_r17=baseline.original_r17_views(previous)
    official=official_vectors(project,panel)

    def trace_both(received):
        stages69,v69=trace(r69,received,program=program)
        stages17,v17=trace(r17,received)
        return stages69,stages17,v69,v17

    raw=as_complex(source[allowed[:2]])
    before69,before17,_,_=trace_both(pair(raw))
    expected,=pipeline(pair(raw))
    torch.testing.assert_close(before69[-1],complex_iq(expected),rtol=3e-4,atol=5e-6)
    torch.testing.assert_close(before17[-1],original(raw),rtol=3e-4,atol=5e-6)
    if reader(before69[-1]).shape!=(2,) or reader(before17[-1]).shape!=(2,):
        raise ValueError('Expected the registered frozen WiSig head')
    print('SOURCE_NO_QUERY_SMOKE_PASS wisig',flush=True)
    output,variance={},{ }
    for view,raw in screen.wisig_observations(rt,panel):
        chunks=[]
        stats=[]
        for begin in range(0,len(raw),128):
            stages69,stages17,v69,v17=trace_both(pair(as_complex(raw[begin:begin+128])))
            chunks.append(tuple(reader(wave) for wave in (*stages69,*stages17)))
            stats.extend(zip(v69.tolist(),v17.tolist(),strict=True))
        for name,parts in zip(NAMES['wisig'],zip(*chunks,strict=True),strict=True):
            output[f'{name}__{view}']=np.concatenate(parts)
        if not np.array_equal(output[f'r69_map2__{view}'],official[view]):
            raise ValueError('R69 final stage differs from the frozen formal control')
        if not np.array_equal(output[f'r17_map3__{view}'],prior_r17[view]):
            raise ValueError('R17 final stage differs from the fixed original R17 predictions')
        ratios=np.asarray(stats)/SCALE**2
        variance[view]={name:dict(median=float(np.median(ratios[:,i])),p90=float(np.quantile(ratios[:,i],.9)))
                        for i,name in enumerate(('r69','r17'))}
        print('MATCHED_MAP_DIAGNOSTIC_PREDICTED',view,len(raw),flush=True)
    return output,variance


def predict(rt):
    numerical_policy()
    dataset=rt['dataset']
    root,runs=Path(rt['run_root']),Path(rt['project'])/'runs'
    panel,previous=source_panel(runs/REFS[dataset],dataset)
    write(root/'panel.json',panel)
    started=monotonic()
    fn=predict_lora if dataset=='lora' else predict_wisig
    output,variance=fn(rt,panel,previous)
    check_output(dataset,output)
    with (root/'screen.npz').open('xb') as store:
        np.savez(store,**output)
    write(root/'technical.json',dict(runtime_seconds=monotonic()-started,variance_ratio=variance,
          peak_cuda_bytes=torch.cuda.max_memory_allocated(),historical_models_evaluation_only=True))
    write(root/'screen-frozen.json',marker(dataset,panel))


def dispatch(runtime, rt, *, runner=None):
    root=Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    gpu=GPUS[rt['dataset']]
    try:
        free=dict(x.replace(' ','').split(',') for x in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())
        if int(free[str(gpu)])<8192:
            raise RuntimeError('Insufficient GPU capacity for matched diagnostics')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x',encoding='utf8') as log:
            worker=subprocess.Popen([sys.executable,'-u','-m',runner or __spec__.name,'predict',str(runtime)],
                                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(root/'state.json',dict(status='PREDICT',pid=worker.pid,gpu=gpu))
            if worker.wait():
                raise RuntimeError('Matched prediction failed. Preserve partial artifacts.')
        write(root/'state.json',dict(status='PREDICTIONS_FROZEN'),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def frozen(root, dataset):
    panel=read(root/'panel.json')
    expected=dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,count=COUNT,
                  receiver=baseline.DUAL_RX[dataset],seed=baseline.DUAL_SEEDS[dataset],historic_exposure=True)
    if any(panel.get(k)!=v for k,v in expected.items()) or read(root/'screen-frozen.json')!=marker(dataset,panel):
        raise ValueError('Expected the exact fixed dual-view diagnostic panel')
    with np.load(root/'screen.npz',allow_pickle=False) as store:
        values={k:store[k].copy() for k in store.files}
    check_output(dataset,values)
    return panel,values


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired, score_lora, score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('A separate CPU truth-last process with unused output is required')
    dataset=args.dataset
    panel,values=frozen(args.screen,dataset)
    frozen(args.other_screen,'wisig' if dataset=='lora' else 'lora')
    a={name:{v:values[f'{name}__{v}'] for v in screen.VIEWS} for name in NAMES[dataset]}
    primary='single_view' if dataset=='lora' else 'r69_map2'

    def summarize(label,predictions,truth,*,receiver,seed):
        predictions[primary]=predictions.pop('candidate')
        comparisons=(('single_view','dual_view'),('single_view','real_gain'),('dual_view','real_gain'))
        if label=='wisig':
            steps=tuple(NAMES['wisig'][:5]),tuple(NAMES['wisig'][5:])
            comparisons=tuple((n,p) for seq in steps for p,n in zip(seq[:-1],seq[1:]))
            comparisons+=tuple((u,v) for u,v in zip(*[seq[:5] for seq in steps],strict=True))
            comparisons+=(('r69_map2','r17_map3'),)
        return dict(status='MATCHED_DIAGNOSTIC_SCORED',dataset=label,receiver=receiver,count=len(truth),
                    truth_last=True,diagnostic_only=True,previously_scored_panel=True,
                    accuracy_percent={k:{v:100*float((y==truth).mean()) for v,y in p.items()} for k,p in predictions.items()},
                    paired={a+'__vs__'+b:{v:paired(predictions[a][v],predictions[b][v],truth,seed)
                                           for v in screen.VIEWS} for a,b in comparisons})

    fn=score_lora if dataset=='lora' else score_wisig
    write(args.output,fn(args,panel,a.pop(primary),additional=a,summarize=summarize))
    print('MATCHED_DIAGNOSTIC_SCORED',dataset,args.output,flush=True)


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    data=read(context)
    rt={k:data[k] for k in ('project','python','frozen_sources')}
    p=PurePosixPath(rt['project'])
    runs,releases=p/'runs',p/'releases'
    name=RUNS[dataset]
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    old=runs/REFS[dataset]
    if dataset=='lora':
        dependencies=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
                      releases/f'{TRAIN_RUN}-release',runs/baseline.RUNS['lora']/'model.pt']
        extras=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        dependencies=source_paths(p)[1:]+[runs/screen.REFERENCE,runs/DURA_CONTROL,runs/R69_RUN,releases/R69_RELEASE]
        extras=('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),release_root=str(releases/f'{name}-release'),
              run_root=str(runs/name),external_releases=list(map(str,[*dependencies,old])))
    release(repo,output,rt,ssh_config,archive_extras=extras)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key,type=Path,required=True)
    for key in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+key,type=Path,required=key in ('screen','other-screen','output'))
    for method in (pub,truth):
        method.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=parser.parse_args()
    if args.action=='score':
        score(args)
    elif args.action=='publish':
        fields=vars(args).copy()
        del fields['action']
        publish(**fields)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected matched diagnostic')
        if args.action=='dispatch':
            dispatch(args.runtime,rt)
        else:
            predict(rt)
