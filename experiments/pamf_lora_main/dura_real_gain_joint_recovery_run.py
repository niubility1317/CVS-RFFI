"""Train native recovery and spectral gain jointly on the registered source roles."""

import argparse
from copy import deepcopy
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
from experiments.pamf_lora_main import dura_real_gain_joint_recovery as method
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as scoring
from experiments.pamf_lora_main import dura_real_gain_repeat_run as repeat
from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as runtime
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import frozen_recovery,update
from experiments.pamf_lora_main.dura_real_gain_evidence_gain import EvidenceGain,GAIN_RANGE
from experiments.pamf_lora_main.dura_real_gain_first_stage import waveform_risk
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE,LORA_ACTION,LORA_GAIN,as_complex
from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error


RUNS={'lora':'20261201-phase1-lora-joint-native-gain-s2026120129-r01',
      'wisig':'20261201-phase1-wisig-joint-native-gain-s2026120141-r01'}
SEEDS={'lora':2026120129,'wisig':2026120141}
RECEIVERS={'lora':'pluto_2','wisig':'14-7'}
COUNTS={'lora':700,'wisig':1200}
STEPS={'lora':3600,'wisig':2400}
LORA_PREVIOUS={'20261128-phase1-lora-balanced-guided-replicate-s2026113857-r01':300,
               '20261130-phase1-lora-local-shape-s2026115185-r01':1000}
WISIG_PREVIOUS=(*repeat.WISIG_PREVIOUS,repeat.RUNS['wisig'])
WISIG_PER_DOMAIN=2400
WISIG_MICROBATCH=2
NAMESPACE='wisig-joint-recovery-independent-2450-source-v1'
POLICY=dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
READOUTS=(('no_joint_gain','no_joint_gain_'),)


def panel(rt):
    if rt['dataset']=='wisig':
        return runtime.select_panel(rt,**POLICY,wisig_previous=WISIG_PREVIOUS,wisig_exposed=16800)
    receiver,seed,count=RECEIVERS['lora'],SEEDS['lora'],COUNTS['lora']
    excluded=set()
    for name,size in LORA_PREVIOUS.items():
        metadata=read(Path(rt['project'])/'runs'/name/'panel.json')
        positions=set(metadata['blind_order_indices'])
        if metadata['receiver']!=receiver or len(positions)!=size or not positions<=set(range(2000)):
            raise ValueError('Expected registered Pluto-2 physical scope')
        excluded.update(positions)
    remaining=np.setdiff1d(np.arange(2000),list(excluded))
    if len(remaining)!=count:
        raise ValueError('Expected exactly 700 unused Pluto-2 development positions')
    return dict(status='FIXED_BEFORE_PREDICTION',dataset='lora',receiver=receiver,count=count,seed=seed,
                blind_order_indices=np.random.default_rng(seed).permutation(remaining).tolist(),historic_exposure=True,
                excluded_panels=list(LORA_PREVIOUS))


def expected(dataset):
    lora=dataset=='lora'
    return dict(status='SOURCE_FROZEN',method='joint_native_real_spectral_gain',dataset=dataset,
                seed=SEEDS[dataset],steps=STEPS[dataset],source_U_count=18000 if lora else 36000,
                source_U_domains=5 if lora else 15,independent_observations_per_source=1 if lora else 2,
                F_reads=int(lora),F_feature_calls=4050 if lora else 0,TX_reads=0,PL_reads=0,V_reads=0,
                target_reads=0,exact_action_reads=0,original_lora_sensor_frozen=lora,
                joint_native_core=lora,joint_r02_r07_r17=not lora,relative_positive_gain_span=GAIN_RANGE)


@torch.no_grad()
def lora_references(batch,aperture,reader,old,steps,domains):
    chunks=[]
    for start in range(1,steps+1,8):
        wave=batch(np.arange(start,min(start+8,steps+1)),clean_only=True)
        frame=aperture(wave)
        reference=torch.complex(frame[:,:,0],frame[:,:,1]).flatten(1)
        chunks.append((reference,reader(frame)[1],old(wave)))
    return tuple(torch.cat(ts).unflatten(0,(steps,domains)) for ts in zip(*chunks,strict=True))


def optimizer(groups):
    adam=torch.optim.AdamW([dict(params=m.parameters(),lr=lr) for m,lr in groups],weight_decay=1e-4)
    return adam,[p for g in adam.param_groups for p in g['params']]


class SourceUpdate:
    """Replay a static forward, backward and clip, then validate before AdamW."""

    def __init__(self,dataset,risk,adam,params,*,graph):
        self.dataset,self.risk,self.adam,self.params=dataset,risk,adam,params
        self.enabled=graph
        self.graph=None

    def capture(self,inputs):
        self.inputs=tuple(t.detach().clone() for t in inputs)
        for _ in range(3):
            self.adam.zero_grad(set_to_none=True)
            loss,_=self.risk(*self.inputs)
            loss.backward()
        self.adam.zero_grad(set_to_none=True)
        stream=torch.cuda.current_stream()
        stream.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.loss,valid=self.risk(*self.inputs)
            self.loss.backward()
            self.norm=torch.nn.utils.clip_grad_norm_(self.params,1.)
            self.valid=valid & torch.isfinite(self.loss) & torch.isfinite(self.norm)

    def __call__(self,step,inputs,modules=()):
        if step==1 or not self.enabled:
            loss,valid=self.risk(*inputs)
            if valid is not None and not bool(valid):
                raise FloatingPointError('Nonfinite source channel estimate')
            update(step,self.dataset,loss,self.adam,self.params,modules)
            return
        if self.graph is None:
            self.capture(inputs)
        for fixed,field in zip(self.inputs,inputs,strict=True):
            fixed.copy_(field)
        self.graph.replay()
        if not bool(self.valid):
            raise FloatingPointError('Nonfinite source loss, action or gradient')
        self.adam.step()
        if step<=2 or step%80==0:
            print('PAIRED_SOURCE_STEP',self.dataset,step,float(self.loss.detach()),float(self.norm),flush=True)


def lora_training_loss(legacy,sensor,gain,aperture,reader,both,clean_iq,clean_feature,clean_anchor,*,static):
    wave,_,action=method.lora_outputs(legacy,sensor,gain,both,static=static)
    restored,preserved=wave.chunk(2)
    visible=aperture(restored)
    actual_iq=torch.complex(visible[:,:,0],visible[:,:,1]).flatten(1)
    feature=1.-F.cosine_similarity(reader(visible)[1],clean_feature,dim=-1,eps=1e-6).mean()
    loss=2*feature+.30*packet_error(actual_iq,clean_iq).mean()+12*packet_error(preserved,clean_anchor).mean()
    return loss,method.action_is_finite(action) if static else None


def fit_lora(rt,gain,rng,*,smoke,graph=True):
    steps=STEPS['lora']
    sensor,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=steps,strong_seed=SEEDS['lora'])
    sensor.eval().requires_grad_(False)
    refs=lora_references(batch,aperture,reader,legacy,1 if smoke else steps,domains)
    legacy.core.requires_grad_(True)
    if graph:
        # The archived Boolean bands are constant, nonpersistent buffers.
        for layer in (legacy.core,legacy.core.innovation):
            layer.noise_band=layer.noise_band.nonzero().flatten()
    adam,params=optimizer(((legacy.core,3e-6),(gain,2e-4)))
    risk=partial(lora_training_loss,legacy,sensor,gain,aperture,reader,static=graph)
    train_step=SourceUpdate('lora',risk,adam,params,graph=graph)
    started=monotonic()
    for step in range(1,3 if smoke else steps+1):
        i=1 if smoke else step
        clean,received=batch(i)
        both=torch.cat((received,clean))
        if step==1:
            with torch.no_grad():
                torch.testing.assert_close(method.lora_restore(legacy,sensor,gain,both),legacy(both),
                                           rtol=0.,atol=0.)
        train_step(step,(both,*(field[i-1] for field in refs)),(legacy.core,gain) if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('LoRa E104 must remain frozen')
    size=sum(p.numel() for m in (legacy,sensor.coarse,sensor.estimator,gain) for p in m.parameters())
    return legacy.core,count,domains,started,size,sum(p.numel() for p in params)


def wisig_pairs(rt,sources,allowed,rng,count,*,smoke):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES,source_routed_view

    rows,domains=cue.wisig_source_positions(rt,sources,allowed,rng,count=count)
    routes=np.arange(len(rows))
    archive_code=None if smoke else Path(rt['frozen_sources']['G'])/'code'
    views=[]
    for visit in range(2):
        wave=source_routed_view(Path(rt['project']),sources,rows,(routes+visit)%len(SOURCE_SCENES),
             namespace=f'{NAMESPACE}/{visit}',archive_code=archive_code,normalize_rms=True)
        views.append(as_complex(wave))
        print('JOINT_SOURCE_VIEW_READY','wisig',visit,len(rows),flush=True)
    return as_complex(sources[rows]),views,domains


def wisig_training_loss(model,gain,both,clean,clean_anchor,signature,*,static):
    result=method.wisig_restore(model,gain,both,static=static)
    recovered,preserved=result.waveform.chunk(2)
    clean_risk=packet_error(preserved,clean_anchor).mean()
    loss=(waveform_risk(recovered,clean,signature)+.35*waveform_risk(result.first[:len(clean)],clean,signature)
          +8*clean_risk+method.source_action_loss(result,both,torch.cat((clean,clean))))
    return loss,method.action_is_finite(result.action) if static else None


def fit_wisig(rt,gain,rng,*,smoke,graph=True):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    sources,allowed,old,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig joint recovery source fit is classifier-free')
    per_group,micro=(1,1) if smoke else (WISIG_PER_DOMAIN,WISIG_MICROBATCH)
    clean,obs,domains=wisig_pairs(rt,sources,allowed,rng,per_group,smoke=smoke)
    clean_anchor,=frozen_recovery(old,(clean,))
    signatures=local_nonlinear_features(clean)
    model=physical.r17.eval().requires_grad_(True)
    groups=((model.frozen.coarse,1e-5),(model.frozen.estimator,2e-5),(model.prior,3e-5),(gain,2e-4))
    adam,params=optimizer(groups)
    risk=partial(wisig_training_loss,model,gain,static=graph)
    train_step=SourceUpdate('wisig',risk,adam,params,graph=graph)
    started=monotonic()
    step=0
    for observed in obs:
        orders=np.stack([rng.permutation(per_group).reshape(-1,micro)+i*per_group for i in range(domains)],axis=1)
        for index in orders:
            step+=1
            rows=torch.tensor(index.reshape(-1).tolist(),device=DEVICE,dtype=torch.long)
            x,y=(w.index_select(0,rows) for w in (clean,observed))
            both=torch.cat((y,x))
            if step==1:
                with torch.no_grad():
                    tested=method.wisig_restore(model,gain,both,static=graph).waveform
                    torch.testing.assert_close(tested,old(both),rtol=3e-4,atol=5e-6)
            inputs=(both,x,clean_anchor.index_select(0,rows),signatures.index_select(0,rows))
            modules=(model.frozen.coarse,model.frozen.estimator,*model.prior,gain) if step==1 else ()
            train_step(step,inputs,modules)
    if step!=(2 if smoke else STEPS['wisig']):
        raise ValueError('Unexpected fixed WiSig source updates')
    size=sum(p.numel() for m in (model,gain) for p in m.parameters())
    return model,len(clean),domains,started,size,sum(p.numel() for p in params)


def fit(rt,*,smoke):
    numerical_policy()
    dataset=rt['dataset']
    seed=SEEDS[dataset]
    start=monotonic()
    train=fit_lora if dataset=='lora' else fit_wisig
    # Both the initial autograd nodes and graph replay must use this stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(seed)
        gain=EvidenceGain().to(DEVICE)
        model,count,domains,started,size,n_train=train(rt,gain,np.random.default_rng(seed),smoke=smoke)
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    proof=expected(dataset)
    if (count,domains)!=(proof['source_U_count'],proof['source_U_domains']):
        raise ValueError('Fixed legal source coverage differs')
    proof.update(parameters=size,trained_parameters=n_train,seconds=monotonic()-start,
                 preparation_seconds=started-start,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 training_execution='fp32_graph_forward_backward_clip_adamw_eager')
    root=Path(rt['run_root'])
    with (root/'model.pt').open('xb') as out:
        torch.save(dict(proof=proof,gain=gain.state_dict(),model=model.state_dict()),out)
    write(root/'fit.json',proof)


def bind(rt,gain,weights):
    dataset=rt['dataset']
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,old,contract,head,tracker,legacy,sensor=boot(rt)
        rows=joint.source_role(Path(old['source_root']),contract,'U_s')[0][:2]
        model=legacy.model
        anchor=deepcopy(model).eval().requires_grad_(False)
        model.core.load_state_dict(weights,strict=True)
        reader=lora_classifier(joint,head,tracker)

        def recover(wave,*,use_gain=True):
            return method.lora_restore(model,sensor,gain,wave,use_gain=use_gain)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,anchor,physical,reader=wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
        joint=None
        rows=source[allowed[:2]]
        model=physical.r17.eval().requires_grad_(False)
        model.load_state_dict(weights,strict=True)

        def recover(wave,*,use_gain=True):
            return method.wisig_restore(model,gain,wave,use_gain=use_gain).waveform
    return joint,rows,reader,anchor,recover


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset,root=rt['dataset'],Path(rt['run_root'])
    checkpoint=torch.load(root/'model.pt',weights_only=True,map_location=DEVICE)
    proof=read(root/'fit.json')
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in expected(dataset).items()):
        raise ValueError('Expected the registered completely frozen source fit')
    gain=EvidenceGain().to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    joint,source,reader,anchor,recover=bind(rt,gain,checkpoint['model'])

    def classify(raw):
        wave=as_complex(raw)
        result,base,disabled=recover(wave),anchor(wave),recover(wave,use_gain=False)
        if not bool(torch.stack([torch.isfinite(w).all() for w in (result,base,disabled)]).all()):
            raise FloatingPointError('Nonfinite joint recovery')
        dose=((result-base).norm(dim=-1)/base.norm(dim=-1).clamp_min(1e-8)).tanh()
        if dataset=='lora':
            record,original,ablated=reader(torch.cat((result,base,disabled))).reshape(3,len(wave))
        else:
            record,original,ablated=(reader(x) for x in (result,base,disabled))
        return record,original,np.asarray(dose.tolist(),dtype=np.float32),ablated

    if classify(source)[0].shape!=(2,):
        raise ValueError('Invalid real source smoke for frozen default head')
    runtime.latency(root,dataset,source[:1],lambda wave:(None,recover(wave)),reader)
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    select=read(root/'panel.json')
    batch=cue.PREDICT_BATCH[dataset]
    if dataset=='lora':
        views=screen.lora_observations(rt,select,joint,batch_size=batch)
    else:
        views=((v,(x[i:i+batch] for i in range(0,len(x),batch))) for v,x in screen.wisig_observations(rt,select))
    results={}
    for view,batches in views:
        screen.store_view(results,view,batches,classify,auxiliary=('no_joint_gain_',))
    scoring.mechanism_readouts(results,dataset,extra=READOUTS,counts=COUNTS)
    screen.write_predictions(root,dataset,RECEIVERS[dataset],COUNTS[dataset],results)


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        paths=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',releases/f'{TRAIN_RUN}-release',
               *(runs/p/'panel.json' for p in LORA_PREVIOUS)]
        extra=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        paths=source_paths(project)[1:]+[runs/screen.REFERENCE,*(runs/p/'panel.json' for p in WISIG_PREVIOUS)]
        extra=('tools/r17_activation_factorization.py',)
    name=RUNS[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),run_root=str(runs/name),
              release_root=str(releases/f'{name}-release'),external_releases=[str(p) for p in paths])
    release(repo,output,rt,ssh_config,archive_extras=extra)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for cmd in ('dispatch','smoke','fit','predict'):
        sub.add_parser(cmd).add_argument('runtime',type=Path)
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
        scoring.score(args,policy=POLICY,extra=READOUTS)
    else:
        rt=read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected joint recovery experiment')
        if args.action=='dispatch':
            run_stages(args.runtime,rt,__spec__.name,panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
