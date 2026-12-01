"""Fit a shared same-packet repeat gain and evaluate fixed Phase1 panels."""

import argparse
from pathlib import Path,PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read,write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_evidence_run as evidence
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as scoring
from experiments.pamf_lora_main import dura_real_gain_repeat_gain as method
from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as runtime
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import update
from experiments.pamf_lora_main.dura_real_gain_first_increment import lora_reference_cache
from experiments.pamf_lora_main.dura_real_gain_first_stage import waveform_risk
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE,LORA_ACTION,LORA_GAIN,as_complex
from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error


RUNS={'lora':'20261201-phase1-lora-repeat-real-gain-s2026120103-r01',
      'wisig':'20261201-phase1-wisig-repeat-real-gain-s2026120117-r01'}
SEEDS={'lora':2026120103,'wisig':2026120117}
RECEIVERS={'lora':'n210_2','wisig':'14-7'}
COUNTS={'lora':700,'wisig':1200}
STEPS={'lora':2000,'wisig':2400}
LORA_PREVIOUS={'20261128-phase1-lora-clean-listwise-replicate-s2026114105-r01':300,
               '20261130-phase1-lora-matched-phase-ablation-s2026115201-r01':1000}
WISIG_PREVIOUS=(*evidence.WISIG_PREVIOUS,evidence.RUNS['wisig'])
WISIG_DOMAIN=800
SOURCE_NAMESPACE='wisig-repeat-context-real-gain-2450-source-v1'
POLICY=dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
READOUTS=(('local_only','local_only_'),)


def panel(rt):
    if rt['dataset']=='wisig':
        return runtime.select_panel(rt,**POLICY,wisig_previous=WISIG_PREVIOUS,wisig_exposed=15600)
    receiver,seed,count=RECEIVERS['lora'],SEEDS['lora'],COUNTS['lora']
    seen=set()
    for name,size in LORA_PREVIOUS.items():
        metadata=read(Path(rt['project'])/'runs'/name/'panel.json')
        rows=set(metadata['blind_order_indices'])
        if metadata['receiver']!=receiver or len(rows)!=size or not rows<=set(range(2000)):
            raise ValueError('Expected registered N210-2 development panel positions')
        seen.update(rows)
    available=np.setdiff1d(np.arange(2000),list(seen))
    if len(available)!=count:
        raise ValueError('Expected 700 remaining registered physical positions')
    return dict(status='FIXED_BEFORE_PREDICTION',dataset='lora',receiver=receiver,count=count,seed=seed,
                blind_order_indices=np.random.default_rng(seed).permutation(available).tolist(),
                excluded_panels=list(LORA_PREVIOUS),historic_exposure=True)


def expected(dataset):
    lora=dataset=='lora'
    return dict(status='SOURCE_FROZEN',method='same_packet_repeat_real_gain',dataset=dataset,seed=SEEDS[dataset],
                steps=STEPS[dataset],source_U_count=10000 if lora else 12000,domains=5 if lora else 15,
                training_F_reads=int(lora),training_F_calls=2250 if lora else 0,training_TX_reads=0,pseudo_labels=0,
                source_V_reads=0,target_reads=0,exact_action_reads=0,base_frozen=True,max_edit=method.MAX_PACKET_EDIT,
                repeated_blocks='phase-tracked LoRa chirps' if lora else 'WiSig window 80:160, four 20-sample blocks')


def fit_lora(rt,gain,rng,*,smoke):
    steps=STEPS['lora']
    sensor,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=steps,strong_seed=SEEDS['lora'])
    sensor.eval().requires_grad_(False)
    references=lora_reference_cache(batch,aperture,reader,1 if smoke else steps,domains)
    params=list(gain.parameters())
    adam=torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started=monotonic()
    for step in range(1,3 if smoke else steps+1):
        i=1 if smoke else step
        clean,received=batch(i)
        both=torch.cat((received,clean))
        prepared=method.prepare_lora(legacy,sensor,both)
        fused=gain(prepared)
        if step==1:
            torch.testing.assert_close(fused,legacy(both),rtol=0.,atol=0.)
        recovered,preserved=fused.chunk(2)
        framed=aperture(recovered)
        ref,clean_vec=(field[i-1] for field in references)
        visible=torch.complex(framed[:,:,0],framed[:,:,1]).flatten(1)
        feature=1.-F.cosine_similarity(reader(framed)[1],clean_vec,dim=-1,eps=1e-6).mean()
        loss=2*feature+.25*packet_error(visible,ref).mean()+10*packet_error(preserved,prepared.anchor[len(clean):]).mean()
        update(step,'lora',loss,adam,params,(gain,) if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('Expected frozen authorized E104 features')
    deployed=sum(p.numel() for m in (legacy,sensor.coarse,sensor.estimator,gain) for p in m.parameters())
    return count,domains,started,deployed


def fit_wisig(rt,gain,rng,*,smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig restore fit uses source IQ without recognition')
    steps,per_group=(2,1) if smoke else (STEPS['wisig'],WISIG_DOMAIN)
    clean,received,domains=cue.wisig_routed_source(rt,source,allowed,rng,count=per_group,namespace=SOURCE_NAMESPACE)
    model=physical.r17.eval().requires_grad_(False)
    count=len(clean)
    cache=method.source_cache(model,torch.cat((received,clean)))
    signatures=local_nonlinear_features(clean)
    plan=np.stack([np.concatenate([rng.permutation(per_group) for _ in range(steps//per_group)])+i*per_group
                   for i in range(domains)],axis=1)
    params=list(gain.parameters())
    optimizer=torch.optim.AdamW(params,lr=3e-4,weight_decay=1e-4)
    started=monotonic()
    for step in range(1,steps+1):
        rows=torch.tensor(plan[step-1].tolist(),device=DEVICE,dtype=torch.long)
        keys=torch.cat((rows,rows+count))
        prepared=method.Prepared(*(f.index_select(0,keys) for f in cache))
        mixed=gain(prepared)
        if step==1:
            original=anchor(torch.cat((received.index_select(0,rows),clean.index_select(0,rows))))
            torch.testing.assert_close(mixed,original,rtol=3e-4,atol=5e-6)
        restored,preserved=mixed.chunk(2)
        x=clean.index_select(0,rows)
        current=packet_error(restored,x)
        old=packet_error(prepared.anchor[:len(x)],x)
        loss=(waveform_risk(restored,x,signatures.index_select(0,rows))+.5*(current-old).relu().mean()
              +8*packet_error(preserved,prepared.anchor[len(x):]).mean())
        update(step,'wisig',loss,optimizer,params,(gain,) if step==1 else ())
    deployed=sum(p.numel() for m in (model,gain) for p in m.parameters())
    return count,domains,started,deployed


def fit(rt,*,smoke):
    numerical_policy()
    dataset=rt['dataset']
    seed=SEEDS[dataset]
    torch.manual_seed(seed)
    start=monotonic()
    gain=method.RepeatGain().to(DEVICE)
    train=fit_lora if dataset=='lora' else fit_wisig
    count,domains,started,deployed=train(rt,gain,np.random.default_rng(seed),smoke=smoke)
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof=expected(dataset)
    if (count,domains)!=(proof['source_U_count'],proof['domains']):
        raise ValueError('Unexpected legal source schedule or groups')
    proof.update(seconds=monotonic()-start,preparation_seconds=started-start,parameters=deployed,
                 trained_parameters=sum(p.numel() for p in gain.parameters()),peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'model.pt').open('xb') as f:
        torch.save(dict(proof=proof,weights=gain.state_dict()),f)
    write(root/'fit.json',proof)


def bind(rt):
    dataset=rt['dataset']
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,old,contract,head,tracker,legacy,sensor=boot(rt)
        rows=joint.source_role(Path(old['source_root']),contract,'U_s')[0]
        reader=lora_classifier(joint,head,tracker)
        return joint,rows[:2],reader,lambda x:method.prepare_lora(legacy.model,sensor,x)

    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,_,physical,reader=wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    model=physical.r17.eval().requires_grad_(False)
    return None,source[allowed[:2]],reader,lambda x:method.prepare_wisig(model,x)


@torch.no_grad()
def predict(rt):
    numerical_policy()
    root,dataset=Path(rt['run_root']),rt['dataset']
    proof=read(root/'fit.json')
    checkpoint=torch.load(root/'model.pt',weights_only=True,map_location=DEVICE)
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in expected(dataset).items()):
        raise ValueError('Expected the preregistered frozen repeat gain')
    model=method.RepeatGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['weights'],strict=True)
    joint,source,reader,prepare=bind(rt)

    def predict_batch(raw):
        prepared=prepare(as_complex(raw))
        fused,local=model(prepared,isolate=True)
        anchor=prepared.anchor
        if not bool(torch.stack([torch.isfinite(x).all() for x in (fused,local,anchor)]).all()):
            raise FloatingPointError('Expected finite repeat-aware IQ')
        dose=((fused-anchor).norm(dim=-1)/anchor.norm(dim=-1).clamp_min(1e-8)).tanh()
        if dataset=='lora':
            candidate,control,ablated=reader(torch.cat((fused,anchor,local))).reshape(3,len(fused))
        else:
            candidate,control,ablated=(reader(x) for x in (fused,anchor,local))
        return candidate,control,np.asarray(dose.tolist(),dtype=np.float32),ablated

    if predict_batch(source)[0].shape!=(2,):
        raise ValueError('Frozen reader must classify a real no-query source batch')
    runtime.latency(root,dataset,source[:1],lambda x:(None,model(prepare(x))),reader)
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    selection=read(root/'panel.json')
    batch=cue.PREDICT_BATCH[dataset]
    if dataset=='lora':
        views=screen.lora_observations(rt,selection,joint,batch_size=batch)
    else:
        views=((v,(x[i:i+batch] for i in range(0,len(x),batch))) for v,x in screen.wisig_observations(rt,selection))
    output={}
    for view,batches in views:
        screen.store_view(output,view,batches,predict_batch,auxiliary=('local_only_',))
    scoring.mechanism_readouts(output,dataset,extra=READOUTS,counts=COUNTS)
    screen.write_predictions(root,dataset,RECEIVERS[dataset],COUNTS[dataset],output)


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        inputs=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',releases/f'{TRAIN_RUN}-release',
                *(runs/p/'panel.json' for p in LORA_PREVIOUS)]
        extra=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        inputs=source_paths(project)[1:]+[runs/screen.REFERENCE,*(runs/p/'panel.json' for p in WISIG_PREVIOUS)]
        extra=('tools/r17_activation_factorization.py',)
    name=RUNS[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),run_root=str(runs/name),
              release_root=str(releases/f'{name}-release'),external_releases=[str(p) for p in inputs])
    release(repo,output,rt,ssh_config,archive_extras=extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    for cmd in (pub,truth):
        cmd.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=parser.parse_args()
    if args.action=='publish':
        publish(args.repo,args.output,args.context,args.ssh_config,args.dataset)
    elif args.action=='score':
        scoring.score(args,policy=POLICY,extra=READOUTS)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected same-packet repeat-gain run')
        if args.action=='dispatch':
            run_stages(args.runtime,rt,__spec__.name,panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
