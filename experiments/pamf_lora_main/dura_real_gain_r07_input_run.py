"""Train and screen R07 input fusion using the matched frozen default heads."""

import argparse
from functools import partial
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_first_stage as early
from experiments.pamf_lora_main import dura_real_gain_native_conditioning_run as previous
from experiments.pamf_lora_main import dura_real_gain_r07_input as method
from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as runtime
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import frozen_recovery, update
from experiments.pamf_lora_main.dura_real_gain_first_increment import lora_reference_cache
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error
from experiments.pamf_restoration.models import pair


RUNS = {'lora':'20261130-phase1-lora-r07-input-gain-s2026115591-r01',
        'wisig':'20261130-phase1-wisig-r07-input-gain-s2026115603-r01'}
SEEDS = {'lora':2026115591,'wisig':2026115603}
RECEIVERS = {'lora':'rtl_9','wisig':'14-7'}
COUNTS = {'lora':800,'wisig':1200}
STEPS = {'lora':2000,'wisig':2400}
LORA_PREVIOUS = cue.RUNS['lora']
WISIG_PREVIOUS = (*previous.CARRY_WISIG_PREVIOUS,previous.CARRY_RUNS['wisig'])
WISIG_PER_DOMAIN = 800
SOURCE_NAMESPACE = 'wisig-r07-input-gain-2450-source-v1'
PANEL = partial(runtime.select_panel,receivers=RECEIVERS,seeds=SEEDS,counts=COUNTS,
                lora_previous=LORA_PREVIOUS,lora_exposed=1200,wisig_previous=WISIG_PREVIOUS,
                wisig_exposed=13200)


def expected(dataset):
    lora=dataset=='lora'
    return dict(status='SOURCE_FROZEN',method='r07_input_spectral_real_gain',dataset=dataset,
                seed=SEEDS[dataset],steps=STEPS[dataset],source_U_count=10000 if lora else 12000,
                source_U_domains=5 if lora else 15,source_visits=1 if lora else 3,
                training_F_reads=int(lora),training_F_calls=2250 if lora else 0,
                training_TX_reads=0,pseudo_labels=0,source_V_reads=0,target_reads=0,
                exact_action_reads=0,lo_generic_only=lora,clean_anchor_iq=True,
                trained=['coarse_gain','r07_point_head','r07_global_head','first_prior'],
                solved_stages=2 if lora else 3)


def configure(sensor,priors,gain):
    modules=method.trainable_groups(sensor,priors,gain)
    rates=(2e-5,2e-5,2e-5,2e-4)
    optimizer=torch.optim.AdamW([dict(params=m.parameters(),lr=lr) for m,lr in zip(modules,rates,strict=True)],
                                weight_decay=1e-4)
    params=[p for group in optimizer.param_groups for p in group['params']]
    return modules,params,optimizer


def fit_lora(rt,gain,rng,*,smoke):
    steps=STEPS['lora']
    sensor,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=steps,strong_seed=SEEDS['lora'])
    sensor.eval().requires_grad_(False)
    modules,params,optimizer=configure(sensor,sensor.priors,gain)
    cache=lora_reference_cache(batch,aperture,reader,1 if smoke else steps,domains)
    started=monotonic()
    for step in range(1,3 if smoke else steps+1):
        index=1 if smoke else step
        clean,observed=batch(index)
        result=method.recover(sensor,sensor.priors,gain,torch.cat((observed,clean)),legacy=legacy)
        fused,preserved=result.waveform.chunk(2)
        if step==1:
            torch.testing.assert_close(result.waveform,result.anchor,rtol=0.,atol=0.)
        reference,feature=(field[index-1] for field in cache)
        framed=aperture(fused)
        proposed=torch.complex(framed[:,:,0],framed[:,:,1]).flatten(1)
        recognition=1.-F.cosine_similarity(reader(framed)[1],feature,dim=-1,eps=1e-6).mean()
        loss=(2*recognition+.25*packet_error(proposed,reference).mean()
              +.15*packet_error(result.first[:len(clean)],clean).mean()
              +6*packet_error(preserved,result.anchor[len(clean):]).mean()+method.source_channel_loss(result,clean))
        update(step,'lora',loss,optimizer,params,modules if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('Frozen LoRa E104 features only')
    return sensor,sensor.priors,count,domains,started,sum(p.numel() for p in legacy.parameters())


@torch.no_grad()
def coarse_cache(sensor,waves):
    return torch.cat([sensor.coarse(pair(batch)) for batch in waves.split(128)])


def fit_wisig(rt,gain,rng,*,smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,reference,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig source fit must stay classifier-free')
    steps,per_group=(2,1) if smoke else (STEPS['wisig'],WISIG_PER_DOMAIN)
    clean,observed,domains=cue.wisig_routed_source(rt,source,allowed,rng,count=per_group,namespace=SOURCE_NAMESPACE)
    count=len(clean)
    model=physical.r17.eval().requires_grad_(False)
    sensor,priors=model.frozen,model.prior
    cached=coarse_cache(sensor,torch.cat((observed,clean)))
    clean_anchor,=frozen_recovery(reference,(clean,))
    orders=np.stack([np.concatenate([rng.permutation(per_group) for _ in range(steps//per_group)])+per_group*i
                     for i in range(domains)],axis=1)
    modules,params,optimizer=configure(sensor,priors,gain)
    started=monotonic()
    for step in range(1,steps+1):
        rows=torch.tensor(orders[step-1].tolist(),device=DEVICE,dtype=torch.long)
        x,y=[wave.index_select(0,rows) for wave in (clean,observed)]
        both=torch.cat((y,x))
        result=method.recover(sensor,priors,gain,both,coarse=cached.index_select(0,torch.cat((rows,rows+count))))
        fused,preserved=result.waveform.chunk(2)
        if step==1:
            torch.testing.assert_close(result.waveform,reference(both),rtol=3e-4,atol=5e-6)
        signature=local_nonlinear_features(x)
        loss=(early.waveform_risk(fused,x,signature)+.5*early.waveform_risk(result.first[:len(x)],x,signature)
              +3*packet_error(preserved,clean_anchor.index_select(0,rows)).mean()+method.source_channel_loss(result,x))
        update(step,'wisig',loss,optimizer,params,modules if step==1 else ())
    return sensor,priors,count,domains,started,0


def fit(rt,*,smoke):
    numerical_policy()
    dataset=rt['dataset']
    start=monotonic()
    torch.manual_seed(SEEDS[dataset])
    gain=method.CoarseRealGain(anchored=dataset=='lora').to(DEVICE)
    trainer=fit_lora if dataset=='lora' else fit_wisig
    sensor,priors,count,domains,started,anchor_parameters=trainer(
        rt,gain,np.random.default_rng(SEEDS[dataset]),smoke=smoke)
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof=expected(dataset)
    if (count,domains)!=(proof['source_U_count'],proof['source_U_domains']):
        raise ValueError('Source study differs from the fixed group budget')
    deployed_priors=(priors[0],priors[-1]) if dataset=='lora' else priors
    all_params={id(p):p for m in (sensor.coarse,sensor.estimator,*deployed_priors,gain) for p in m.parameters()}
    proof.update(seconds=monotonic()-start,preparation_seconds=started-start,
                 parameters=sum(p.numel() for p in all_params.values())+anchor_parameters,
                 trained_parameters=sum(p.numel() for p in all_params.values() if p.requires_grad),
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder=Path(rt['run_root'])
    with (folder/'model.pt').open('xb') as f:
        torch.save(dict(proof=proof,gain=gain.state_dict(),first=priors[0].state_dict(),
                        point=sensor.estimator.core.out.state_dict(),global_action=sensor.estimator.global_head.state_dict()),f)
    write(folder/'fit.json',proof)


def inference_parts(rt,checkpoint):
    dataset=rt['dataset']
    lora=dataset=='lora'
    gain=method.CoarseRealGain(anchored=lora).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    if lora:
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,old,contract,head,tracker,legacy,sensor=boot(rt)
        source=joint.source_role(Path(old['source_root']),contract,'U_s')[0]
        allowed=np.arange(len(source))
        reader=lora_classifier(joint,head,tracker)
        priors=sensor.priors
        original=None
        legacy=legacy.model
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,original,physical,reader=wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
        model=physical.r17.eval().requires_grad_(False)
        sensor,priors=model.frozen,model.prior
        joint=legacy=None
    return joint,source,allowed,reader,original,sensor,priors,gain,legacy


def bind(rt,checkpoint):
    joint,source,allowed,reader,original,sensor,priors,gain,legacy=inference_parts(rt,checkpoint)
    priors[0].load_state_dict(checkpoint['first'],strict=True)
    sensor.estimator.core.out.load_state_dict(checkpoint['point'],strict=True)
    sensor.estimator.global_head.load_state_dict(checkpoint['global_action'],strict=True)
    recover=partial(method.recover,sensor,priors,gain,legacy=legacy)
    return joint,source,allowed,reader,original,recover


MECHANISM_READOUTS=(('first_map','first_map_'),('no_coarse_gain','no_coarse_gain_'))


def mechanism_readouts(values,dataset,*,extra=MECHANISM_READOUTS,counts=COUNTS,views=screen.VIEWS):
    classes=10 if dataset=='lora' else 6
    extras={}
    for label,prefix in (('original_anchor','anchor_'),*extra):
        extras[label]={v:values[prefix+v] for v in views}
        if any(x.shape!=(counts[dataset],) or x.dtype!=np.int16 or ((x<0)|(x>=classes)).any()
               for x in extras[label].values()):
            raise ValueError('Incomplete registered blinded mechanism readouts')
    return extras


@torch.no_grad()
def predict(rt):
    numerical_policy()
    root,dataset=Path(rt['run_root']),rt['dataset']
    checkpoint=torch.load(root/'model.pt',weights_only=True,map_location=DEVICE)
    proof=read(root/'fit.json')
    if proof!=checkpoint['proof'] or any(proof.get(k)!=v for k,v in expected(dataset).items()):
        raise ValueError('Expected the registered R07 source-only checkpoint')
    joint,source,allowed,reader,original,recover=bind(rt,checkpoint)
    panel=read(root/'panel.json')
    batch=cue.PREDICT_BATCH[dataset]

    def main_outputs(observed):
        result=recover(observed)
        anchor=result.anchor if original is None else original(observed)
        return anchor,result.waveform,result.first

    def predict_batch(raw):
        observed=as_complex(raw)
        anchor,wave,first=main_outputs(observed)
        without_gain=recover(observed,use_gain=False).waveform
        if not bool(torch.stack([torch.isfinite(z).all() for z in (wave,anchor,first,without_gain)]).all()):
            raise FloatingPointError('Expected finite current-packet predictions')
        dose=((wave-anchor).norm(dim=-1)/anchor.norm(dim=-1).clamp_min(1e-8)).tanh()
        if dataset=='lora':
            candidate,control,ability,ablated=reader(torch.cat((wave,anchor,first,without_gain))).reshape(4,len(wave))
        else:
            candidate,control,ability,ablated=(reader(z) for z in (wave,anchor,first,without_gain))
        return candidate,control,np.asarray(dose.tolist(),dtype=np.float32),ability,ablated

    if predict_batch(source[allowed[:2]])[0].shape!=(2,):
        raise ValueError('Expected real source-only output from the unchanged default head')
    def timed_deployment(wave):
        result=recover(wave)
        return result.anchor,result.waveform

    runtime.latency(root,dataset,source[allowed[:1]],timed_deployment,reader)
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    if dataset=='lora':
        observations=screen.lora_observations(rt,panel,joint,batch_size=batch)
    else:
        observations=((v,(x[i:i+batch] for i in range(0,len(x),batch))) for v,x in screen.wisig_observations(rt,panel))
    output={}
    for view,batches in observations:
        screen.store_view(output,view,batches,predict_batch,auxiliary=('first_map_','no_coarse_gain_'))
    mechanism_readouts(output,dataset)
    screen.write_predictions(root,dataset,RECEIVERS[dataset],COUNTS[dataset],output)


def score(args,*,policy=None,extra=MECHANISM_READOUTS):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import finish,paired,score_lora,score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('Independent CPU-only scoring with an unused output is required')
    dataset=args.dataset
    if policy is None:
        policy=dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
    views=policy.get('views',screen.VIEWS)
    panel,values=screen.frozen(args.screen,dataset,**policy)
    other='wisig' if dataset=='lora' else 'lora'
    _,other_values=screen.frozen(args.other_screen,other,**policy)
    mechanism_readouts(other_values,other,extra=extra,counts=policy['counts'],views=views)
    extras=mechanism_readouts(values,dataset,extra=extra,counts=policy['counts'],views=views)
    candidate={view:values[view] for view in views}

    def summarize(label,all_predictions,truth,*,receiver,seed):
        result=finish(label,all_predictions,truth,receiver=receiver,seed=seed,views=views)
        clean_pairs={}
        for name,pred in all_predictions.items():
            if name!='candidate':
                stats=paired(candidate['clean'],pred['clean'],truth,seed)
                del stats['passes']
                clean_pairs[name]=stats
        result['clean_pairs']=clean_pairs
        return result

    score_one=score_lora if dataset=='lora' else score_wisig
    result=score_one(args,panel,candidate,additional=extras,summarize=summarize,views=views)
    result['mean_relative_dose_tanh']={view:float(values['dose_'+view].mean()) for view in views}
    write(args.output,result)
    print('FUSION_SCREEN_TRUTH_LAST_SCORED',dataset,args.output,flush=True)


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    name=RUNS[dataset]
    if dataset=='lora':
        deps=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
              releases/f'{TRAIN_RUN}-release',runs/LORA_PREVIOUS/'panel.json']
        extra=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        deps=source_paths(project)[1:]+[runs/screen.REFERENCE,*(runs/p/'panel.json' for p in WISIG_PREVIOUS)]
        extra=('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),run_root=str(runs/name),
              release_root=str(releases/f'{name}-release'),external_releases=list(map(str,deps)))
    release(repo,output,rt,ssh_config,archive_extras=extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for command in ('dispatch','smoke','fit','predict'):
        sub.add_parser(command).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    for command in (pub,truth):
        command.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=parser.parse_args()
    if args.action=='score':
        score(args)
    elif args.action=='publish':
        publish(args.repo,args.output,args.context,args.ssh_config,args.dataset)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected R07 input-fusion runtime')
        if args.action=='dispatch':
            run_stages(args.runtime,rt,__spec__.name,PANEL)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
