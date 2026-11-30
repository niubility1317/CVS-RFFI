"""Fit frozen-R07 evidence gains and screen both matched target panels."""

import argparse
from functools import partial
from pathlib import Path,PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read,write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_evidence_gain as method
from experiments.pamf_lora_main import dura_real_gain_first_stage as early
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as prior
from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as base
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import frozen_recovery,update
from experiments.pamf_lora_main.dura_real_gain_first_increment import lora_reference_cache
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE,LORA_ACTION,LORA_GAIN,as_complex
from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error


RUNS={'lora':'20261130-phase1-lora-r07-evidence-gain-s2026115641-r01',
      'wisig':'20261130-phase1-wisig-r07-evidence-gain-s2026115653-r01'}
SEEDS={'lora':2026115641,'wisig':2026115653}
RECEIVERS={'lora':'b200_mini_2','wisig':'14-7'}
COUNTS={'lora':800,'wisig':1200}
STEPS={'lora':2000,'wisig':2400}
LORA_PREVIOUS=('20261128-phase1-lora-expanded-gate-replicate-s2026113697-r01',
               '20261128-phase1-lora-frequency-oracle-replicate-s2026113745-r01',
               '20261128-phase1-lora-learned-gate-replicate-s2026113633-r01',
               '20261128-phase1-lora-r07-hard-margin-replicate-s2026113393-r01')
WISIG_PREVIOUS=(*prior.WISIG_PREVIOUS,prior.RUNS['wisig'])
WISIG_PER_DOMAIN=800
NAMESPACE='wisig-fixed-r07-evidence-2450-source-v1'
POLICY=dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
READOUTS=(('no_evidence_gain','no_evidence_gain_'),)


def panel(rt):
    if rt['dataset']=='wisig':
        return base.select_panel(rt,**POLICY,wisig_previous=WISIG_PREVIOUS,wisig_exposed=14400)
    receiver,seed,count=RECEIVERS['lora'],SEEDS['lora'],COUNTS['lora']
    runs=Path(rt['project'])/'runs'
    excluded=set()
    for name in LORA_PREVIOUS:
        previous=read(runs/name/'panel.json')
        indices=set(previous['blind_order_indices'])
        if previous['receiver']!=receiver or len(indices)!=300 or any(not 0<=x<2000 for x in indices):
            raise ValueError('Expected fixed registered LoRa development panels')
        excluded.update(indices)
    pool=np.setdiff1d(np.arange(2000),list(excluded))
    if len(pool)!=count:
        raise ValueError('Expected the fixed 800-row remaining LoRa scope')
    chosen=np.random.default_rng(seed).permutation(pool).tolist()
    return dict(status='FIXED_BEFORE_PREDICTION',dataset='lora',receiver=receiver,count=count,seed=seed,
                blind_order_indices=chosen,excluded_panels=list(LORA_PREVIOUS),historic_exposure=True)


def proof_fields(dataset):
    lora=dataset=='lora'
    return dict(status='SOURCE_FROZEN',method='fixed_r07_evidence_real_gain',dataset=dataset,seed=SEEDS[dataset],
                steps=STEPS[dataset],source_U_count=10000 if lora else 12000,source_U_domains=5 if lora else 15,
                training_F_reads=int(lora),training_F_calls=2250 if lora else 0,training_TX_reads=0,
                pseudo_labels=0,source_V_reads=0,target_reads=0,exact_action_reads=0,generic_lora_pairs=lora,
                original_r02_r07_frozen=True,original_lora_core_frozen=lora,train_first_prior=not lora,
                max_gain_change=method.GAIN_RANGE)


def fit_lora(rt,gain,rng,*,smoke):
    steps=STEPS['lora']
    sensor,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=steps,strong_seed=SEEDS['lora'])
    sensor.eval().requires_grad_(False)
    cache=lora_reference_cache(batch,aperture,reader,1 if smoke else steps,domains)
    params=list(gain.parameters())
    optimizer=torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started=monotonic()
    for step in range(1,3 if smoke else steps+1):
        index=1 if smoke else step
        clean,observed=batch(index)
        both=torch.cat((observed,clean))
        fused,anchor=method.lora_restore(legacy,sensor,gain,both)
        proposal,preserved=fused.chunk(2)
        if step==1:
            torch.testing.assert_close(anchor,legacy(both),rtol=0.,atol=0.)
            torch.testing.assert_close(fused,anchor,rtol=0.,atol=0.)
        reference,target_feature=(x[index-1] for x in cache)
        frame=aperture(proposal)
        candidate=torch.complex(frame[:,:,0],frame[:,:,1]).flatten(1)
        feature=1.-F.cosine_similarity(reader(frame)[1],target_feature,dim=-1,eps=1e-6).mean()
        loss=2*feature+.25*packet_error(candidate,reference).mean()+12*packet_error(preserved,anchor[len(clean):]).mean()
        update(step,'lora',loss,optimizer,params,(gain,) if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('LoRa E104 feature weights must remain frozen')
    size=sum(p.numel() for m in (legacy,sensor.coarse,sensor.estimator,gain) for p in m.parameters())
    return None,count,domains,started,size,sum(p.numel() for p in params)


def fit_wisig(rt,gain,rng,*,smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig does not load recognition during source fitting')
    steps,per_group=(2,1) if smoke else (STEPS['wisig'],WISIG_PER_DOMAIN)
    clean,observed,domains=cue.wisig_routed_source(rt,source,allowed,rng,count=per_group,namespace=NAMESPACE)
    model=physical.r17.eval().requires_grad_(False)
    select=method.source_context_cache(model.frozen,torch.cat((observed,clean)))
    expected,=frozen_recovery(anchor,(clean,))
    count=len(clean)
    indices=np.stack([np.concatenate([rng.permutation(per_group) for _ in range(steps//per_group)])+i*per_group
                      for i in range(domains)],axis=1)
    learned=model.prior[0].requires_grad_(True)
    params=[*learned.parameters(),*gain.parameters()]
    optimizer=torch.optim.AdamW([dict(params=learned.parameters(),lr=2e-5),dict(params=gain.parameters(),lr=2e-4)],
                                weight_decay=1e-4)
    started=monotonic()
    for step in range(1,steps+1):
        rows=torch.tensor(indices[step-1].tolist(),device=DEVICE,dtype=torch.long)
        x,y=[w.index_select(0,rows) for w in (clean,observed)]
        both=torch.cat((y,x))
        state=select(torch.cat((rows,rows+count)))
        restored,first=method.wisig_restore(model.prior,gain,both,state)
        if step==1:
            torch.testing.assert_close(restored,anchor(both),rtol=3e-4,atol=5e-6)
        candidate,preserved=restored.chunk(2)
        identity=packet_error(preserved,expected.index_select(0,rows)).mean()
        signal=local_nonlinear_features(x)
        loss=early.waveform_risk(candidate,x,signal)+.65*early.waveform_risk(first[:len(x)],x,signal)+6*identity
        update(step,'wisig',loss,optimizer,params,(learned,gain) if step==1 else ())
    size=sum(p.numel() for m in (model,gain) for p in m.parameters())
    return learned,count,domains,started,size,sum(p.numel() for p in params)


def fit(rt,*,smoke):
    numerical_policy()
    dataset=rt['dataset']
    seed=SEEDS[dataset]
    start=monotonic()
    torch.manual_seed(seed)
    gain=method.EvidenceGain().to(DEVICE)
    solve=fit_lora if dataset=='lora' else fit_wisig
    learned,count,domains,started,size,trained=solve(rt,gain,np.random.default_rng(seed),smoke=smoke)
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof=proof_fields(dataset)
    if (count,domains)!=(proof['source_U_count'],proof['source_U_domains']):
        raise ValueError('Source scope differs from the preregistered schedule')
    proof.update(parameters=size,trained_parameters=trained,seconds=monotonic()-start,
                 preparation_seconds=started-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof,gain=gain.state_dict(),first=None if learned is None else learned.state_dict()),stream)
    write(root/'fit.json',proof)


def lora_readout(rt,gain):
    from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

    joint,_,old,contract,head,tracker,legacy,sensor=boot(rt)
    source=joint.source_role(Path(old['source_root']),contract,'U_s')[0]
    reader=lora_classifier(joint,head,tracker)

    def recover(wave,*,diagnostic=False):
        result,anchor=method.lora_restore(legacy.model,sensor,gain,wave)
        return (result,anchor,anchor) if diagnostic else result

    return joint,source[:2],reader,recover


def wisig_readout(rt,gain,weights):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader=wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    model=physical.r17.eval().requires_grad_(False)
    model.prior[0].load_state_dict(weights,strict=True)

    def recover(wave,*,diagnostic=False):
        state=method.wisig_context(model.frozen,wave)
        result,_=method.wisig_restore(model.prior,gain,wave,state)
        if not diagnostic:
            return result
        no_gain,_=method.wisig_restore(model.prior,gain,wave,state,use_gain=False)
        return result,anchor(wave),no_gain

    return None,source[allowed[:2]],reader,recover


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset,root=rt['dataset'],Path(rt['run_root'])
    checkpoint=torch.load(root/'model.pt',weights_only=True,map_location=DEVICE)
    proof=read(root/'fit.json')
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in proof_fields(dataset).items()):
        raise ValueError('Expected the archived source-only evidence gain')
    gain=method.EvidenceGain().to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    if dataset=='lora':
        if checkpoint['first'] is not None:
            raise ValueError('LoRa did not train a DURA prior')
        joint,source,reader,recover=lora_readout(rt,gain)
    else:
        joint,source,reader,recover=wisig_readout(rt,gain,checkpoint['first'])

    def predict_batch(raw):
        wave=as_complex(raw)
        result,anchor,ablated=recover(wave,diagnostic=True)
        if not bool(torch.stack([torch.isfinite(x).all() for x in (result,anchor,ablated)]).all()):
            raise FloatingPointError('Evidence gain must produce finite IQ')
        dose=((result-anchor).norm(dim=-1)/anchor.norm(dim=-1).clamp_min(1e-8)).tanh()
        if dataset=='lora':
            result_label,anchor_label=reader(torch.cat((result,anchor))).reshape(2,len(wave))
            ablated_label=anchor_label
        else:
            result_label,anchor_label,ablated_label=(reader(x) for x in (result,anchor,ablated))
        return result_label,anchor_label,np.asarray(dose.tolist(),dtype=np.float32),ablated_label

    if predict_batch(source)[0].shape!=(2,):
        raise ValueError('Frozen default head source-only readout is incomplete')
    base.latency(root,dataset,source[:1],lambda wave:(None,recover(wave)),reader)
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    selected=read(root/'panel.json')
    batch=cue.PREDICT_BATCH[dataset]
    if dataset=='lora':
        views=screen.lora_observations(rt,selected,joint,batch_size=batch)
    else:
        views=((v,(x[i:i+batch] for i in range(0,len(x),batch))) for v,x in screen.wisig_observations(rt,selected))
    values={}
    for view,batches in views:
        screen.store_view(values,view,batches,predict_batch,auxiliary=('no_evidence_gain_',))
    prior.mechanism_readouts(values,dataset,extra=READOUTS,counts=COUNTS)
    screen.write_predictions(root,dataset,RECEIVERS[dataset],COUNTS[dataset],values)


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        dependencies=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',releases/f'{TRAIN_RUN}-release',
                      *(runs/p/'panel.json' for p in LORA_PREVIOUS)]
        extra=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        dependencies=source_paths(project)[1:]+[runs/screen.REFERENCE,*(runs/p/'panel.json' for p in WISIG_PREVIOUS)]
        extra=('tools/r17_activation_factorization.py',)
    name=RUNS[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),run_root=str(runs/name),
              release_root=str(releases/f'{name}-release'),external_releases=[str(p) for p in dependencies])
    release(repo,output,rt,ssh_config,archive_extras=extra)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    for cmd in (pub,truth):
        cmd.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=p.parse_args()
    if args.action=='publish':
        publish(args.repo,args.output,args.context,args.ssh_config,args.dataset)
    elif args.action=='score':
        prior.score(args,policy=POLICY,extra=READOUTS)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected fixed R07 evidence-gain run')
        if args.action=='dispatch':
            run_stages(args.runtime,rt,__spec__.name,panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
