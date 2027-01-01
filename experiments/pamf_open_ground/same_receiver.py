"""Source-only counterfactual registration with equal packet budgets and distinct dates."""
from itertools import combinations
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import changing_roster as prev, radio_realism as radios, radio_variation
from .metrics import threshold, unit
from .new_population import load_tail, output
from .reinforce import native_features
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

ROWS=['receiver_gallery']
PARENTS={"repl":"20261229-phase1-pamf-e75-long-open-wisig-m8-r44/repl_e75","brepel":"20261229-phase1-pamf-e75-long-open-wisig-m8-r44/brepel_e75","mix0":"20261230-phase1-pamf-wisig-negative-volume-m8-r50/mix0_e75","ex432":"20261230-phase1-pamf-wisig-negative-volume-m8-r50/ex432_e75","pOwn54":"20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/pOwn54_e75","tonePair":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/tonePair_e75","halfRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfRandG_e75","fullRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRandG_e75","joint54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint54_e75","sOnly":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sOnly_e75","axis162":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis162_e75"}
STYLES=['phaseSpread','oneTap','independentSpread']
DRAW=2027010105
CONDITIONS=['same5','other5','same20','other20','multi20']
TAGS=prev.TAGS
STAGES=prev.STAGES
MASKS=list(combinations(range(6),2))


def validate(c,rows=ROWS,parents=PARENTS):
    require(c['rows']==rows and c['source_run']==SOURCE_RUN and c['model_seed']==SEED
            and c['role']=='V' and c['steps']==c['epochs']==0 and c['models']==['E50',*parents]
            and c['parents']==parents and c['styles']==STYLES and c['draw']==DRAW
            and c['stages']==STAGES and c['references']==TAGS and c['shots']==[5,20]
            and c['conditions']==CONDITIONS and c['readout']=='native'
            and c['scenes']==list(SCENES[1:]),'Unexpected receiver comparison or data role')


def draw():
    rng=np.random.default_rng(DRAW)
    # Per cell: 70 centroid records + 3*26 genuine records + 152 residual records per TX.
    # Within each cohort use 780 distinct residuals from the pool of 912.
    donors=np.stack([rng.permutation(912)[:780].reshape(30,26) for _ in range(45)]).reshape(15,3,30,26)
    labels=np.stack([rng.permutation(30)+30*i for i in range(3)])
    blank=np.broadcast_to(np.arange(6),(15,3,36,6))
    order=np.stack([rng.permutation(6) for _ in range(15*3*36*4)]).reshape(15,3,36,24)
    scenes=np.concatenate([order[...,:20],blank],axis=-1)
    return donors,labels,scenes


def make(waves,style,donors,labels):
    require(waves.shape==(15,6,300,256) and style in STYLES,'Expected single V bank')
    cell=waves[:,:,:70].mean(2)
    mean=cell.mean(1,keepdims=True)
    delta=radio_variation.direction(cell,DRAW+1,90,style)
    noise=(waves[:,:,148:]-cell[:,:,None]).reshape(15,912,256)
    generated=(mean+delta)[:,labels][:,:,:,None]+noise[np.arange(15)[:,None,None,None],donors]
    genuine=waves[:,:,70:148].reshape(15,6,3,26,256).transpose(0,2,1,3,4)
    return np.concatenate([genuine,generated/radios.rms(generated)],axis=2)


def inputs(waves,style,plan,order,rx,day,ids):
    donors,labels,scenes=plan
    records=make(waves,style,donors,labels)
    actual=order[:,:,70:148].reshape(15,6,3,26).transpose(0,2,1,3)
    keys=np.empty(scenes.shape,dtype=object)
    keys[:,:,:6]=np.asarray(ids)[actual]
    keys[:,:,6:]=np.array([f'RX-V-{DRAW}-{j}' for j in range(15*3*30*26)]).reshape(15,3,30,26)
    cells=np.broadcast_to(order[:,0,0,None,None,None],scenes.shape).ravel()
    iq=radios.packet(records)
    received=np.empty_like(iq)
    require(len(set(keys.ravel()))==len(iq)==42120 and scenes.min()==0 and scenes.max()==5,
            'Missing reference or duplicated physical keys')
    for s,scene in enumerate(SCENES[1:]):
        take=np.flatnonzero(scenes.ravel()==s)
        received[take]=simulate(iq,take,rx[cells],day[cells],keys.ravel(),scene)
    return np.concatenate([radios.packet(records[:,:,:,:20]),received])


def layout():
    q=np.repeat(np.arange(15),2)
    day=(q%3+np.tile([1,2],15))%3
    same=3*(q//3)+day
    other=3*((q[:,None]//3+np.arange(1,5))%5)+day[:,None]
    return q,same,other


def panels(features,tag):
    require(features.shape==(15*3*36*46,160) and tag in TAGS and np.isfinite(features).all(),
            'Incomplete source features')
    cut=15*3*36*20
    x=unit(features)
    received=x[cut:].reshape(15,3,36,26,160)
    support=x[:cut].reshape(15,3,36,20,160) if tag==TAGS[0] else received[:,:,:,:20]
    parts=support.reshape(15,3,36,4,5,160).mean(4)
    centers=parts.mean(3)
    q,same,other=layout()
    probes=received[q,:,:,20:].reshape(30,3,216,160)
    def sim(ref):
        return (probes@unit(ref).transpose(0,1,3,2)).reshape(30,3,36,6,36)
    yield 'same20',0,sim(centers[same])
    for j in range(4):
        yield 'same5',j,sim(parts[same,:,:,j])
        yield 'other20',j,sim(centers[other[:,j]])
        yield 'other5',j,sim(parts[other[:,j],:,:,j])
        mixed=np.stack([parts[other[:,k],:,:,(k+j)%4] for k in range(4)]).mean(0)
        yield 'multi20',j,sim(mixed)


def real_mask(sim,tau):
    """Remove exactly two of the original six from the gallery. Same query waveforms."""
    six=sim[:,:,:6,:,:6].reshape(-1,6,6,6)
    parts=[]
    for pair in MASKS:
        keep=[i for i in range(6) if i not in pair]
        scores=six[...,keep]
        good=scores[:,keep].argmax(-1)==np.arange(4)[None,:,None]
        known=scores[:,keep].max(-1)
        unknown=scores[:,list(pair)].max(-1)
        accepted=known>=tau
        a=(accepted&good).mean()
        r=(unknown<tau).mean()
        parts.append((a,r,(~accepted&good).mean(),2*a*r/(a+r) if a+r else 0.))
    return dict(zip(('masked_A','masked_R','masked_lost','masked_H'),map(float,np.mean(parts,0))))


@torch.no_grad()
def predict(row,parents=PARENTS):
    started=perf_counter()
    out=output(row)
    out.mkdir()
    root=Path.cwd().parents[1]
    rt,c,files=ground_context(root)
    source=root/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{SEED}'/'source'
    rt['PAMF_sources']={str(SEED):str(source)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,c,'cuda:0',SEED,training_runtime=True)
    x,order,_,_=source_rows(files,c,'L_s')
    raw,_=native_features(reader,x[order.ravel()])
    tau=threshold(array(raw).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    paths=prev.source_loader(root,source,c,tau,parents,True)
    write(out/'freeze.json',dict(row=row,seed=SEED,models=paths,stages=STAGES,target_reads=0,
          updates=0,U_reads=0,styles=STYLES,references=TAGS,draw=DRAW,conditions=CONDITIONS))
    x,order,rx,day=source_rows(files,c,'V')
    require(order.shape==(15,6,300) and len(x)==27000,'Incorrect source role')
    a=x[order]
    waves=(a[...,0,:]+1j*a[...,1,:]).astype(np.complex128)
    waves/=radios.rms(waves)
    plan=draw()
    signals={}
    for style in STYLES:
        signals[style]=inputs(waves,style,plan,order,rx,day,c['role_ids']['V'])
        print('FROZEN_INPUTS',style,len(signals[style]),round(perf_counter()-started,2),flush=True)
    for key in paths:
        if key!='E50':
            load_tail(reader,Path(paths[key]['source']),source)
        for style,iq in signals.items():
            raw,_=native_features(reader,iq)
            with (out/f'{key}_{style}.npy').open('xb') as f:
                np.save(f,array(raw),allow_pickle=False)
        print('FROZEN_PREDICTION',key,len(signals),round(perf_counter()-started,2),flush=True)
    write(out/'predicted.json',dict(row=row,models=list(paths),styles=STYLES,stages=STAGES,
          seconds=perf_counter()-started,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def score(row,parents=PARENTS):
    out=output(row)
    f,p=[read(out/n) for n in ('freeze.json','predicted.json')]
    require(p['row']==row==f['row'] and list(f['models'])==p['models']==['E50',*parents] and
            p['styles']==f['styles']==STYLES and p['stages']==f['stages']==STAGES and
            f['updates']==f['target_reads']==f['U_reads']==0 and f['conditions']==CONDITIONS,
            'Missing frozen predictions')
    results=[]
    for name,source in f['models'].items():
        tau=source['thresholds']['native']
        for style in STYLES:
            features=np.load(out/f'{name}_{style}.npy',allow_pickle=False)
            for tag in TAGS:
                for scheme,j,sim in panels(features,tag):
                    stats=prev.metrics(sim,tau)
                    stats[0].update(real_mask(sim,tau))
                    results.extend(dict(model=name,style=style,reference=tag,scheme=scheme,
                                        rotation=j,**x)for x in stats)
        print('AUDITED',name,flush=True)
    write(out/'complete.json',dict(row=row,results=results))
    print('SCORED',row,len(results),flush=True)


if __name__=='__main__':
    name=sys.argv[1]
    require(name in ROWS,'Unexpected receiver study')
    (score if sys.argv[2:]==['score'] else predict)(name)
