"""Train and compare independent dual-direction heads in native WiSig and LoRa."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import dura_gain_stack_study as old
from . import evidence_conditioned_study as io

SEEDS={'unsigned':2026121073,'signed':2026121081,'robust':2026121091,'dose':2026121097,'bounded':2026121103,'physical':2026121107}
FROZEN_SIGNED='20261210-phase1-signed-parallel-direction-lora-wisig-s2026121081-r01'
FROZEN_BOUNDED='20261210-phase1-bounded-context-lora-wisig-s2026121103-r01'
STACK='20261210-phase1-dura-realgain-stack-lora-wisig-s2026121061-r02'
R69='20261210-phase1-lora-r69-realgain-local-stack-s2026121067-r01'


def panel(project,side,profile="unsigned"):
    with np.load(project/'runs'/STACK/side/'held'/'predictions.npz',allow_pickle=False) as a:
        avoid=a['ids'].copy()
    if side=='lora':
        with np.load(project/'runs'/R69/'held'/'prediction.npz',allow_pickle=False) as a:
            avoid=np.concatenate((avoid,a['ids']))
    previous=tuple(SEEDS)[:tuple(SEEDS).index(profile)]
    avoid=np.concatenate((avoid,*(panel(project,side,p)[0] for p in previous)))
    seed=SEEDS[profile]
    ids,rx,day=old.panel(project,side,seed=seed,exclude=avoid)
    rng=np.random.default_rng(seed+1)
    wave_idx=np.sort(np.concatenate([rng.choice(np.flatnonzero(rx==r),36,replace=False) for r in np.unique(rx)]))
    return ids,rx,day,wave_idx


def prepare(project,side,folder,profile):
    old.prepare(project,side,folder,selection=panel(project,side,profile)[:3])


def partitions(groups,side):
    rng=np.random.default_rng(SEEDS['unsigned'])
    expect=15 if side=='wisig' else 5
    if len(np.unique(groups))!=expect:
        raise ValueError('Unexpected native receiver/session partition')
    draw=[rng.choice(np.flatnonzero(groups==g),(720+120)//expect,replace=False) for g in np.unique(groups)]
    n=720//expect
    first=np.concatenate([q[:n] for q in draw])
    second=np.concatenate([q[n:] for q in draw])
    if len(first)!=720 or len(second)!=120 or np.intersect1d(first,second).size:
        raise ValueError('Source-U training and validation must be physically disjoint')
    return first,second


@torch.no_grad()
def cache(fork,bank,rows,batch,geometry):
    views=[bank[key][rows.tolist()].cuda() for key in ('clean','left','right')]
    recorded=torch.cat(views)
    pieces=[geometry(fork(y)) for y in recorded.split(batch)]
    features,base,proposals=(torch.cat(x) for x in zip(*pieces,strict=True))
    clean=(torch.arange(len(recorded),device='cuda:0')<len(rows))[:,None]
    return features,base,proposals,views[0].repeat(3,1),recorded,clean


def mode_sets(net,profile):
    return {'unsigned':(net.MODES,net.READOUTS),'signed':(net.SIGNED_MODES,net.SIGNED_READOUTS),
            'robust':(net.ROBUST_MODES,net.ROBUST_READOUTS),'dose':(net.DOSE_MODES,net.DOSE_READOUTS),
            'bounded':(net.BUDGET_MODES,net.BUDGET_READOUTS),
            'physical':(net.PHYSICAL_MODES,net.PHYSICAL_READOUTS)}[profile]


@torch.no_grad()
def calibrate(net,model,data,mode,batch):
    features,_,proposals,_,_,clean=data
    indices=torch.arange(len(clean),device=clean.device).split(batch)
    values=torch.cat([model(features[ix],proposals[ix],mode)[2].amax(1) for ix in indices])
    q=torch.quantile(values[~clean.squeeze(-1)].flatten(),values.new_tensor([.4,.6,.8])).tolist()
    floor=.003 if mode in net.SMALL_STEP_MODES else .015
    if mode in net.FIXED_DOSE_MODES:
        clean_scores=values[clean.squeeze(-1)].amax(-1)
        floor=max(floor,float(torch.quantile(clean_scores,.99,interpolation='higher')))
    thresholds=sorted({floor,*[max(floor,x) for x in q]})
    def cost(t):
        return sum(float(net.guarded_cost(model,tuple(x[ix] for x in data),mode,t))*len(ix)
                   for ix in indices)/len(clean)
    score,negative_threshold=min((cost(t),-t) for t in thresholds)
    return score,-negative_threshold


def train(project,side,root,steps,batch,width,profile):
    from . import parallel_iq_direction as net
    fork=net.Fork(project,side)
    source=project/'runs'/old.U_RUN[side]/'legal-source-pairs.pt'
    bank=torch.load(str(source),map_location='cpu',mmap=True,weights_only=True)
    rows=bank['source_group_rows']
    groups=np.asarray(rows.tolist() if torch.is_tensor(rows) else rows)
    if len(set(bank['physical_u_rows']))!=len(groups):
        raise ValueError('Nonunique physical source-U samples')
    a,b=partitions(groups,side)
    fork.smoke(bank['left'][b[:2].tolist()].cuda())
    print('PARALLEL_REAL_CHECKPOINT_SMOKE_PASS',side,flush=True)
    train_set=cache(fork,bank,a,batch,net.geometry)
    print('PARALLEL_PROPOSAL_CACHE',side,'fit',len(train_set[0]),flush=True)
    val_set=cache(fork,bank,b,batch,net.geometry)
    print('PARALLEL_PROPOSAL_CACHE',side,'validation',len(val_set[0]),flush=True)
    del fork,bank
    mode_list,_=mode_sets(net,profile)
    options={'unsigned':2,'signed':4,'robust':4,'dose':12,'bounded':4,'physical':4}[profile]
    seed=SEEDS[profile]
    if profile!='unsigned':
        def extend(data):
            return (*data[:2],net.candidate_actions(data[2],profile),*data[3:])
        train_set,val_set=extend(train_set),extend(val_set)
    thresholds={}
    for mode in mode_list:
        torch.manual_seed(seed)
        model=net.make_selector(width,options,mode).cuda()
        def effective(data):
            actions=net.small_step_actions(data[2],data[4],data[1],mode) if mode in net.SMALL_STEP_MODES else data[2]
            return (*data[:2],actions,*data[3:])
        train_mode,val_mode=effective(train_set),effective(val_set)
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.002)
        rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
        best,at,state=float('inf'),None,None
        for step in range(1,steps+1):
            idx=torch.randint(len(train_set[0]),(batch,),device='cuda:0')
            opt.zero_grad(set_to_none=True)
            loss=net.objective(model,*(x[idx] for x in train_mode),mode)
            if not bool(loss.isfinite()):
                raise FloatingPointError(mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            rate.step()
            if step==1 or step%160==0 or step==steps:
                if profile in ('robust','dose','bounded','physical'):
                    score,threshold=calibrate(net,model,val_mode,mode,batch)
                else:
                    threshold=None
                    with torch.no_grad():
                        chunks=torch.arange(len(val_set[0]),device='cuda:0').split(batch)
                        score=sum(float(net.objective(model,*(x[j] for x in val_set),mode,wave_only=True))*len(j)
                                  for j in chunks)/len(val_set[0])
                if score<best:
                    best,at,state=score,step,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    thresholds[mode]=threshold
                print('PARALLEL_FIT',side,mode,step,steps,float(loss),score,flush=True)
        cfg=dict(side=side,mode=mode,seed=seed,step=at,steps=steps,score=best,width=width,options=options,
                 fit_packets=len(a),validation_packets=len(b),parameters=sum(p.numel() for p in model.parameters()))
        with (root/f'{mode}.pt').open('xb') as dest:
            torch.save(dict(config=cfg,state=state),dest)
        bench.write_json(root/f'{mode}.json',cfg)
        print('PARALLEL_FROZEN',side,mode,at,flush=True)
        if profile in ('robust','dose','bounded','physical'):
            bench.write_json(root/f'{mode}-guard.json',dict(side=side,min_utility=thresholds[mode]))
        elif mode==mode_list[-1]:
            model.load_state_dict(state,strict=True)
            with torch.no_grad():
                features,_,proposals,_,_,clean=val_set
                bins=torch.nonzero(~clean.squeeze(-1)).flatten().split(batch)
                utility=torch.cat([model(features[ix],proposals[ix],mode)[2].amax(1) for ix in bins])
                threshold=max(.015,float(torch.quantile(utility,.60)))
            bench.write_json(root/'guard.json',dict(side=side,min_utility=threshold,source_validation_tiles=utility.numel()))


@torch.no_grad()
def predict(project,side,folder,models,batch,profile):
    from . import parallel_iq_direction as net
    ids,rx,day,small=panel(project,side,profile)
    mode_list,readouts=mode_sets(net,profile)
    fork=net.Fork(project,side)
    teacher=identity.reader(project,side)
    def load_head(root,m,expected_options):
        saved=torch.load(root/f'{m}.pt',map_location='cpu',weights_only=True)
        cfg=saved['config']
        if cfg['side']!=side or cfg['mode']!=m:
            raise ValueError('Wrong same-domain frozen selector')
        options=cfg.get('options',2)
        if options!=expected_options:
            raise ValueError('Wrong candidate count for this profile')
        head=net.make_selector(cfg['width'],options,m).cuda().eval()
        head.load_state_dict(saved['state'],strict=True)
        return head
    def load_gate(path):
        guard=json.loads(path.read_text(encoding='utf8'))
        if guard['side']!=side or not np.isfinite(guard['min_utility']):
            raise ValueError('Wrong source-only gate')
        return guard['min_utility']
    options={'unsigned':2,'signed':4,'robust':4,'dose':12,'bounded':4,'physical':4}[profile]
    heads=[load_head(models,m,options) for m in mode_list]
    if profile in ('robust','dose','bounded','physical'):
        signed=project/'runs'/FROZEN_SIGNED/side/'models'
        signed_head=load_head(signed,'signed_benefit',4)
        signed_threshold=load_gate(signed/'guard.json')
        guard=[load_gate(models/f'{m}-guard.json') for m in mode_list]
    else:
        guard=load_gate(models/'guard.json')
    if profile=='physical':
        bounded=project/'runs'/FROZEN_BOUNDED/side/'models'
        budget_head=load_head(bounded,'budget_003',4)
        budget_gate=load_gate(bounded/'budget_003-guard.json')
    smoke=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    fork.smoke(smoke)
    if teacher(smoke).shape!=(2,identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Wrong native default recognizer')
    print('PARALLEL_REAL_RECOGNIZER_SMOKE_PASS',side,flush=True)
    matrix,edits,active=[],[],[]
    for scene in bench.SCENES:
        a=bench.load_npz(folder/f'{scene}.npz')
        if str(a['side'])!=side or str(a['scene'])!=scene or any(
                not np.array_equal(a[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Independent physical panel differs')
        decided,changed,waveforms,masklist=[],[],[],[]
        for start in range(0,len(ids),batch):
            end=min(len(ids),start+batch)
            y=io.arr_tensor(a['raw'][start:end],'cuda:0')
            features,base,proposals=net.geometry(fork(y))
            train_actions=net.candidate_actions(proposals,profile)
            actions=[net.small_step_actions(train_actions,y,base,mode) if mode in net.SMALL_STEP_MODES else train_actions
                     for mode in mode_list]
            model_outputs=[model(features,a,mode) for model,a,mode in zip(heads,actions,mode_list,strict=True)]
            fixed=(.25*proposals[:,0],.25*proposals[:,1])
            ungated=tuple(v[0] for v in model_outputs)
            if profile in ('robust','dose','bounded','physical'):
                signed_actions=net.signed_actions(proposals)
                _,signed_logits,signed_utils=signed_head(features,signed_actions,'signed_benefit')
                previous,_=net.guarded_action(signed_logits,signed_utils,signed_actions,signed_threshold)
                applied=[net.guarded_action(logits,utils,a,t,fixed_dose=profile in ('dose','bounded','physical'))
                         for (_,logits,utils),a,t in zip(model_outputs,actions,guard,strict=True)]
                if profile=='physical':
                    # The soft mixtures are a training surrogate; every physical readout applies one candidate.
                    ungated=tuple(net.guarded_action(logits,utils,a,-float('inf'),fixed_dose=True)[0]
                                  for (_,logits,utils),a in zip(model_outputs,actions,strict=True))
                    budget_actions=net.budget_actions(signed_actions,y,'budget_003')
                    _,budget_logits,budget_utility=budget_head(features,budget_actions,'budget_003')
                    frozen_budget,_=net.guarded_action(budget_logits,budget_utility,budget_actions,budget_gate,
                                                       fixed_dose=True)
                corrections=(*fixed,previous,*ungated,*(a[0] for a in applied))
                if profile=='physical':
                    corrections=(*corrections,frozen_budget)
                mask=applied[-1][1]
            elif profile=='signed':
                _,logits,utils=model_outputs[-1]
                guarded,mask=net.guarded_action(logits,utils,train_actions,guard)
                corrections=(*fixed,*ungated,guarded)
            else:
                _,logits,utils=model_outputs[-1]
                permitted=utils>guard
                probs=logits.softmax(1)[:,1:]*permitted
                guarded=.8*(probs[...,None]*train_actions).sum(1)
                corrections=(*fixed,*ungated,guarded)
                mask=permitted.any(1)
            if profile=='signed':
                learned=(model_outputs[0][0],model_outputs[1][0])
                amplitude=tuple(net.power(d).sqrt() for d in learned)
                common=torch.minimum(*amplitude)
                matched=tuple(d*common/q.clamp_min(1e-10) for d,q in zip(learned,amplitude,strict=True))
                corrections=(*corrections,*matched)
            waves=(y,base.flatten(-2),*((base+d).flatten(-2) for d in corrections))
            logits=[teacher(w) for w in waves]
            if any(t.shape!=(len(y),identity.CLASSES_PER_SIDE[side]) or not bool(t.isfinite().all()) for t in logits):
                raise ValueError('Malformed native logits')
            decided.append(np.asarray([l.argmax(-1).tolist() for l in logits],dtype=np.int16))
            changed.append(np.asarray([(w!=waves[1]).any(-1).tolist() for w in waves]))
            masklist.append(np.asarray(mask.any(-1).tolist()))
            which=small[(small>=start)&(small<end)]-start
            if which.size:
                idx=torch.tensor(which.tolist(),device='cuda:0')
                waveforms.append(np.stack([io.np_complex(w[idx]) for w in waves],1))
        matrix.append(np.concatenate(decided,axis=-1))
        edits.append(np.concatenate(changed,axis=-1).sum(-1))
        active.append(np.concatenate(masklist).sum())
        bench.save_npz(folder/'wave'/f'{scene}.npz',ids=ids[small],modes=readouts,waves=np.concatenate(waveforms))
        print('PARALLEL_PREDICTED',side,scene,len(ids),active[-1],flush=True)
    bench.save_npz(folder/'predictions.npz',side=side,ids=ids,rx=rx,day=day,modes=readouts,scenes=bench.SCENES,
                   predictions=np.stack(matrix),edits=np.stack(edits),guard_packets=np.asarray(active))


def wave_score(folder,ids,scenes,labels,side):
    clean=bench.load_npz(folder/'clean.npz')
    source_rows=old.consensus.aligned_rows(ids,clean['ids'])
    x=clean['raw'][source_rows]
    robustness=any(m in labels for m in ('robust_shape_guarded','dose_grid_guarded','context_budget_006_guarded','smooth_gain_phase_guarded'))
    all_metrics=[]
    shape_metrics=[]
    for scene in scenes[1:]:
        payload=bench.load_npz(folder/'wave'/f'{scene}.npz')
        if not np.array_equal(ids,payload['ids']) or tuple(payload['modes'])!=labels:
            raise ValueError('Waveform output panel mismatch')
        rms=lambda wave:np.mean(np.abs(wave)**2,axis=-1)
        waves=payload['waves']
        y,b=waves[:,0],waves[:,1]
        corr=np.mean(x.conj()*b,axis=-1,keepdims=True)
        phase=np.where(np.abs(corr)>1e-8,corr/np.maximum(np.abs(corr),1e-8),1.)
        target=x*phase*np.sqrt((rms(b)/rms(x).clip(1e-8))[:,None])
        need=target-b
        d=waves-b[:,None]
        norm=(rms(need)+.003*rms(y)).clip(1e-8)[:,None]
        projection=np.mean((d*need[:,None].conj()).real,axis=-1)
        edit=rms(d)
        all_metrics.append(np.stack(((2*projection-edit)/norm,
           (edit-projection**2/rms(need).clip(1e-9)[:,None]).clip(0)/norm,
           (projection<0).astype(float),np.sqrt(edit/rms(y).clip(1e-8)[:,None])),2))
        if robustness:
            n=32 if side=='wisig' else 128
            level=rms(y)[:,None,None,None].clip(1e-8)
            z=waves.reshape(*waves.shape[:-1],-1,n)
            ref=target.reshape(len(target),1,-1,n)

            def local_shape(w):
                magnitude=(np.abs(w)**2).mean(-1,keepdims=True).clip(1e-9)
                covariances=[(w[...,lag:]*w[...,:-lag].conj()).mean(-1,keepdims=True)/magnitude
                             for lag in (1,4,8)]
                return np.concatenate((.25*np.log((magnitude/level).clip(1e-8)).clip(-12,8),
                                       *(part for cov in covariances for part in (cov.real,cov.imag))),-1)

            deviations=((local_shape(z)-local_shape(ref))**2).mean(-1)
            change=deviations-deviations[:,1:2]
            shape_metrics.append(np.stack((change.mean(-1),(change>1e-7).mean(-1)),-1))
    m=np.concatenate(all_metrics,axis=0).mean(0)
    metrics=('paired_gain','orthogonal','negative_direction_fraction','edit_rms')
    if robustness:
        m=np.concatenate((m,np.concatenate(shape_metrics,axis=0).mean(0)),axis=1)
        metrics=(*metrics,'local_shape_error_delta','local_shape_worse_fraction')
    return {label:dict(zip(metrics,v.tolist(),strict=True)) for label,v in zip(labels,m,strict=True)}


def score(project,side,folder,profile):
    from . import parallel_iq_direction as net
    _,READOUTS=mode_sets(net,profile)
    ids,rx,day,small=panel(project,side,profile)
    s=bench.load_npz(folder/'predictions.npz')
    pred=s['predictions']
    if (str(s['side'])!=side or tuple(s['modes'])!=READOUTS or tuple(s['scenes'])!=bench.SCENES
            or pred.shape!=(7,len(READOUTS),len(ids)) or pred.min()<0 or pred.max()>=identity.CLASSES_PER_SIDE[side]
            or any(not np.array_equal(s[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Independent scoring requires all tenable native predictions frozen')
    geometry=wave_score(folder,ids[small],bench.SCENES,READOUTS,side)
    truth=identity.source_truth(project,side,ids,rx)
    hit=pred==truth[None,None]
    summary={}
    comparisons={'unsigned':(0,1,4),'signed':(0,1,4,7),'robust':(0,1,4,7),'dose':(0,1,4),
                 'bounded':(0,1,4,8),'physical':(0,1,4,11)}[profile]
    for i,m in enumerate(READOUTS):
        pairs={}
        for j in comparisons:
            d=hit[:,i].astype(int)-hit[:,j].astype(int)
            pairs[READOUTS[j]]=dict(practical=bench.paired(d[1:].mean(0),rx),low=bench.paired(d[-1],rx),
                                    gained=(d>0).sum(1).tolist(),lost=(d<0).sum(1).tolist())
        summary[m]=dict(total=int(hit[1:,i].sum()),correct=hit[:,i].sum(1).tolist(),
                        clean_changed_vs_strong=int(s['edits'][0,i]),comparisons=pairs)
    bench.write_json(folder/'score.json',dict(side=side,n=len(ids),wave_packets=len(small),scenes=bench.SCENES,
          results=summary,waveform=geometry,guard_packets=s['guard_packets'].tolist()))
    print('PARALLEL_INDEPENDENT_TRUTH_LAST_COMPLETE',side,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','train','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--profile',choices=tuple(SEEDS),default='unsigned')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.project,a.side,a.root,a.profile)
    elif a.stage=='train':train(a.project,a.side,a.root,a.steps,a.batch,a.width,a.profile)
    elif a.stage=='predict':predict(a.project,a.side,a.root,a.models,a.batch,a.profile)
    else:score(a.project,a.side,a.root,a.profile)


if __name__=='__main__':
    main()
