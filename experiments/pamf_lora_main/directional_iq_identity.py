"""Strict source-only replay, frozen native head and independent paired scoring."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from . import adaptive_iq_frontend_confirm as observer
from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import directional_iq_recovery as net
from . import directional_iq_study as study
from . import evidence_conditioned_consensus as prior
from . import evidence_conditioned_identity as first
from . import evidence_conditioned_recovery as core
from . import evidence_conditioned_study as fit
from .evidence_conditioned_oracle import remove_action_shape

PACKETS_PER_RX=120
WAVE_PER_RX=36
SEED=2026121031


def panel(project,side,profile='direction'):
    groups=[identity.panel(project,side,part)[0] for part in ('first','second','fresh')]
    excluded=np.concatenate((*groups,first.panel(project,side)[0],prior.panel(project,side)[0]))
    if side=='wisig':
        folder=prior.wisig_v(project)
        ids,rx,day=(prior.load_array(folder,k) for k in ('physical_ids','rx_i','day_i'))
        if len(ids)!=27000:
            raise ValueError('WiSig complete source-V mapping expected')
    else:
        with np.load(identity.lora_source(project)/'V_metadata.npz',allow_pickle=False) as meta:
            ids=meta['ids']
            rx=np.asarray(identity.SOURCE)[meta['rx_i']]
        day=np.full(ids.shape,'unavailable')
    seed,per_rx=SEED,PACKETS_PER_RX
    if profile=='dose':
        excluded=np.concatenate((excluded,panel(project,side)[0]))
        seed,per_rx=2026121047,240 if side=='wisig' else PACKETS_PER_RX
    elif profile=='confirm':
        if side!='wisig':
            raise ValueError('The fixed larger confirmation is registered for WiSig only')
        excluded=np.concatenate((excluded,panel(project,side)[0],panel(project,side,'dose')[0]))
        seed,per_rx=2026121053,600
    rng=np.random.default_rng(seed)
    receivers=np.unique(rx)
    if len(receivers)!=5:
        raise ValueError('Expected the five registered source receivers')
    keep=~np.isin(ids,excluded)
    chosen=np.sort(np.concatenate([rng.choice(np.flatnonzero(keep&(rx==r)),per_rx,replace=False)
                                   for r in receivers]))
    views=(ids[chosen],rx[chosen],day[chosen])
    if len(np.unique(views[0]))!=5*per_rx or np.intersect1d(views[0],excluded).size:
        raise ValueError('Test sample overlaps a previous source panel')
    part=np.random.default_rng(seed+1)
    wave_ix=np.sort(np.concatenate([part.choice(np.flatnonzero(views[1]==r),WAVE_PER_RX,replace=False) for r in receivers]))
    return *views,wave_ix


def prepare(project,side,root,front,profile='direction'):
    ids,rx,day,small=panel(project,side,profile)
    if side=='wisig':
        folder=prior.wisig_v(project)
        positions=prior.aligned_rows(ids,prior.load_array(folder,'physical_ids'))
        samples=prior.load_array(folder,'iq')[positions]
        clean=samples[:,0]+1j*samples[:,1]
        simulator=prior.archive_channel(project/'releases'/prior.WISIG_GENERATOR/'code'/'leo_practical'/'channel.py')
        def replay(i,scene):
            return prior.replay_wisig(clean[i],rx[i],day[i],ids[i],scene,simulator)
    else:
        clean,replay=prior.replay_inputs(project,side,ids,rx,day)
    front_model=joblib.load(front/'fitted.joblib')
    policy=json.loads((front/'policy.json').read_text(encoding='utf8'))
    if front_model['side']!=side or policy['side']!=side:
        raise ValueError('Frontend calibration belongs to the other dataset')
    for scene in bench.SCENES:
        if scene=='clean':
            raw=z=np.asarray(clean,dtype=np.complex64)
        else:
            received=[replay(i,scene) for i in range(len(ids))]
            raw=np.asarray([d[0] for d in received],dtype=np.complex64)
            z=np.asarray([received[i][1] for i in small],dtype=np.complex64)
        y=identity.aligned_receipt(raw,side,scene)
        obs=observer.physical_observations(y,side,front_model,policy)
        s=np.column_stack((obs['noise_power'][0],obs['interval'].T,obs['enabled'])).astype(np.float32)
        cp,ct=(np.stack(a) for a in zip(*(core.consensus_evidence(row,side) for row in y),strict=True))
        sp,st=(np.stack(a) for a in zip(*(core.peer_evidence(row,side) for row in y),strict=True))
        bench.save_npz(root/f'{scene}.npz',ids=ids,rx=rx,day=day,side=side,scene=scene,
                       raw=raw,y=y,delta=obs['directions'][0],taps=obs['action'],state=s,peer=cp,trust=ct,sp=sp,st=st)
        z=z[small] if scene=='clean' else z
        gauge=z if scene=='clean' else remove_action_shape(clean[small],z,side)
        bench.save_npz(root/'wave-truth'/f'{scene}.npz',ids=ids[small],scene=scene,z=z,gauge=gauge)
        print('DIRECTIONAL_PREPARED',side,scene,len(ids),len(small),flush=True)


def records(panel_data,saved,side,scene):
    if (str(saved['side'])!=side or str(saved['scene'])!=scene or
            any(not np.array_equal(saved[k],v) for k,v in zip(('ids','rx','day'),panel_data,strict=True))):
        raise ValueError('Independent test panel does not match its registered physical rows')


def readouts(profile):
    if profile in ('dose','confirm'):
        from .directional_iq_dose import READOUTS
        return READOUTS
    return study.READOUTS


def frozen_model(profile,side,model,peer,innovation,device,parent):
    if profile in ('dose','confirm'):
        from .directional_iq_dose import FrozenDose
        return FrozenDose(side,model,parent,peer,innovation,device)
    return study.Frozen(side,model,peer,innovation,device)


@torch.no_grad()
def smoke(project,side,model,peer,innovation,profile='direction',parent=None):
    device='cuda:0'
    reader=identity.reader(project,side)
    frozen=frozen_model(profile,side,model,peer,innovation,device,parent)
    y=torch.randn(2,prior.CONFIG[side]['length'],dtype=torch.complex64,device=device)
    taps=torch.zeros((2,9),dtype=y.dtype,device=device)
    taps[:,4]=1.
    state=torch.ones((2,4),device=device)*.1
    state[0,3]=0.
    trust=torch.full_like(y.real,.3)
    outputs,route=frozen((y,-.03*y,taps,state,y,trust),y,trust,torch.ones_like(y.real,dtype=torch.bool))
    for wave in outputs:
        logits=reader(wave)
        if not torch.equal(wave[0],y[0]) or logits.shape!=(2,identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError('Native head smoke or disabled-state identity failed')
    print('DIRECTIONAL_REAL_CHECKPOINT_SMOKE_PASS',side,flush=True)


@torch.no_grad()
def predict(project,side,root,model,peer,innovation,batch,profile='direction',parent=None):
    ids,rx,day,small=panel(project,side,profile)
    modes=readouts(profile)
    device='cuda:0'
    reader=identity.reader(project,side)
    frozen=frozen_model(profile,side,model,peer,innovation,device,parent)
    labels=[]
    selected=[]
    clean_changed=np.zeros(len(modes),dtype=int)
    for scene_i,scene in enumerate(bench.SCENES):
        saved=bench.load_npz(root/f'{scene}.npz')
        records((ids,rx,day),saved,side,scene)
        out,wave_parts,selection=[],[],[]
        for start in range(0,len(ids),batch):
            stop=min(start+batch,len(ids))
            cut=slice(start,stop)
            y,d,h,s,p,q,raw,sp,st=(fit.arr_tensor(saved[k][cut],device) for k in (*fit.INPUTS,'raw','sp','st'))
            scene_rows=torch.full((len(y),),scene_i,device=device)
            valid=net.coordinates(side,scene_rows,y)
            waves,used=frozen((y,d,h,s,p,q),sp,st,valid)
            aligned=(raw,*(identity.classifier_coordinates(w,raw,side,scene) for w in waves[1:]))
            if not all(bool(w.isfinite().all()) for w in aligned):
                raise FloatingPointError('Nonfinite frozen restoration')
            logits=[reader(w) for w in aligned]
            if not all(t.shape==(len(y),identity.CLASSES_PER_SIDE[side]) and bool(t.isfinite().all()) for t in logits):
                raise ValueError('Unexpected native head contract')
            out.append(np.asarray([t.argmax(-1).tolist() for t in logits],dtype=np.int16))
            selection.append(used.flatten().tolist())
            if scene=='clean':
                clean_changed+=np.asarray([int((w!=raw).any(-1).sum()) for w in aligned])
            positions=small[(small>=start)&(small<stop)]-start
            if positions.size:
                idx=torch.tensor(positions.tolist(),device=device)
                wave_parts.append(np.stack([fit.np_complex(w[idx]) for w in aligned],axis=1))
        labels.append(np.concatenate(out,axis=-1))
        selected.append(np.concatenate(selection))
        bench.save_npz(root/'wave-prediction'/f'{scene}.npz',ids=ids[small],scene=scene,
                       modes=modes,waves=np.concatenate(wave_parts),routed=selected[-1][small])
        print('DIRECTIONAL_PREDICTED',side,scene,len(ids),int(selected[-1].sum()),flush=True)
    bench.save_npz(root/'identity-prediction.npz',side=side,ids=ids,rx=rx,day=day,scenes=bench.SCENES,
                   modes=modes,predictions=np.stack(labels),routed=np.stack(selected),clean_changed=clean_changed)


def wave_metrics(root,ids,rx,side,profile):
    modes=readouts(profile)
    base=4 if profile=='direction' else 5
    metrics=[]
    for scene in bench.SCENES[1:]:
        a=bench.load_npz(root/'wave-prediction'/f'{scene}.npz')
        b=bench.load_npz(root/'wave-truth'/f'{scene}.npz')
        fit.identical(a,b,('ids','scene'))
        offset=24 if side=='wisig' else 0
        if not np.array_equal(a['ids'],ids) or tuple(a['modes'])!=modes or a['waves'].shape[:2]!=(len(ids),len(modes)):
            raise ValueError('Missing paired waveform predictions')
        waves,z,gauge=a['waves'][...,offset:],b['z'][:,offset:],b['gauge'][:,offset:]
        observed=waves[:,0]
        n=observed-z
        norm=np.sum(np.abs(n)**2,axis=-1).clip(1e-8)[:,None]
        edit=observed[:,None]-waves
        p=np.sum((edit*n[:,None].conj()).real,axis=-1)/norm
        orth=np.sum(np.abs(edit-p[...,None]*n[:,None])**2,axis=-1)/norm
        resid=np.sum(np.abs(waves-z[:,None])**2,axis=-1)/norm
        ground=np.mean(np.abs(waves-gauge[:,None])**2,axis=-1)/np.mean(np.abs(gauge)**2,axis=-1).clip(1e-8)[:,None]
        true_resid=np.mean(np.abs(waves[:,base]-z)**2,axis=-1)/np.mean(np.abs(observed)**2,axis=-1).clip(1e-8)
        metrics.append((p,orth,resid,ground,a['routed'],true_resid))
    p,ort,res,ground,gates,quality=(np.stack(a) for a in zip(*metrics,strict=True))
    m={name:dict(projection=float(p[:,:,i].mean()),orthogonal=float(ort[:,:,i].mean()),
                 residual=float(res[:,:,i].mean()),gauge_error=float(ground[:,:,i].mean()),
                 residual_gain_vs_previous=bench.paired((res[:,:,2]-res[:,:,i]).mean(0),rx),
                 orthogonal_gain_vs_previous=bench.paired((ort[:,:,2]-ort[:,:,i]).mean(0),rx),
                 gauge_gain_vs_shape_base=bench.paired((ground[:,:,base]-ground[:,:,i]).mean(0),rx),
                 gauge_shape_base=modes[base])
       for i,name in enumerate(modes)}
    m['route_diagnostics']=dict(routed=int(gates.sum()),total=int(gates.size),
           selected_true_residual=float(np.median(quality[gates])) if gates.any() else None,
           remaining_true_residual=float(np.median(quality[~gates])) if (~gates).any() else None)
    return m


def score(project,side,root,profile='direction'):
    ids,rx,day,small=panel(project,side,profile)
    modes=readouts(profile)
    base=4 if profile=='direction' else 5
    saved=bench.load_npz(root/'identity-prediction.npz')
    pred=saved['predictions']
    if (str(saved['side'])!=side or tuple(saved['scenes'])!=bench.SCENES or tuple(saved['modes'])!=modes
            or any(not np.array_equal(saved[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))
            or pred.shape!=(7,len(modes),len(ids)) or pred.min()<0 or pred.max()>=identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Independent scorer requires all seven views and readouts frozen')
    waveform=wave_metrics(root,ids[small],rx[small],side,profile)
    truth=identity.source_truth(project,side,ids,rx)
    hit=pred==truth[None,None]
    paired={}
    for i,name in enumerate(modes):
        checks={}
        for j,other in enumerate(modes):
            if other not in ('raw','previous_peer','previous_innovation',modes[base],'protected_half'):
                continue
            d=hit[:,i].astype(int)-hit[:,j].astype(int)
            checks[other]=dict(practical=bench.paired(d[1:].mean(0),rx),low_urban=bench.paired(d[-1],rx),
                               improved=(d>0).sum(1).tolist(),harmed=(d<0).sum(1).tolist())
        paired[name]=dict(correct=hit[:,i].sum(1).tolist(),total=int(hit[1:,i].sum()),
                          clean_changed=int(saved['clean_changed'][i]),comparisons=checks)
    low=saved['routed'][1:]
    delta=hit[1:,6].astype(int)-hit[1:,base].astype(int)
    bench.write_json(root/'score.json',dict(side=side,physical_packets=len(ids),scenes=bench.SCENES,
        identity=paired,wave_physical_packets=len(small),wave=waveform,
        low_route=dict(changed_correct=int(delta[low].sum()),routed=int(low.sum()),total=int(low.size))))
    print('DIRECTIONAL_INDEPENDENT_TRUTH_LAST_COMPLETE',side,len(ids),len(small),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','smoke','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    for key in ('front','models','peer','innovation','parent'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--batch',type=int,default=28)
    p.add_argument('--profile',choices=('direction','dose','confirm'),default='direction')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.project,a.side,a.root,a.front,a.profile)
    elif a.stage=='smoke':smoke(a.project,a.side,a.models,a.peer,a.innovation,a.profile,a.parent)
    elif a.stage=='predict':predict(a.project,a.side,a.root,a.models,a.peer,a.innovation,a.batch,a.profile,a.parent)
    else:score(a.project,a.side,a.root,a.profile)


if __name__=='__main__':
    main()
