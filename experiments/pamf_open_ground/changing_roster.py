"""Changing V-only galleries. Fixed L cutoffs, frozen readers and paired practical channels."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import radio_realism as radios, radio_variation, reference_open
from .metrics import threshold, unit
from .new_population import inspect, load_tail, output
from .reinforce import native_features
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

ROWS = ['changing']
EXTENSIONS = {"pOwn54":"20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/pOwn54_e75","toneKeep":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/toneKeep_e75","tonePair":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/tonePair_e75","hybBase":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/hybBase_e75","hybKeep":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/hybKeep_e75","hybPair":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/hybPair_e75","txBase":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/txBase_e75","txKeep":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/txKeep_e75","txPair":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/txPair_e75","fullRand":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRand_e75","fullRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRandG_e75","fullNear":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullNear_e75","fullNearG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullNearG_e75","halfRand":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfRand_e75","halfRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfRandG_e75","halfNear":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfNear_e75","halfNearG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfNearG_e75"}
MODELS = ['E50', *EXTENSIONS]
STAGES = [6,8,11,16,26]
STYLES = ['tone','phaseSpread','oneTap','independentSpread']
SEQUENCE = 2026127691
TAGS = ['clean_support','mixed_support']


def validate(c, rows=ROWS, extensions=EXTENSIONS):
    require(c['rows']==rows and c['source_run']==SOURCE_RUN and c['model_seed']==SEED and
            c['role']=='V' and c['steps']==c['epochs']==0 and c['models']==['E50',*extensions]
            and c['parents']==extensions and c['styles']==STYLES and c['draw']==SEQUENCE
            and c['stages']==STAGES and c['references']==TAGS and c['shots']==20
            and c['scenes']==list(SCENES[1:]), 'Changing-roster conditions or source authority changed')


def draw():
    """Three separate cohorts, each with six measured and 30 virtual devices."""
    rng=np.random.default_rng(SEQUENCE)
    # Do not reuse any of the 70 template observations, 33 measured observations
    # or any residual record within a condition. A given donor has a single role.
    noise=np.stack([rng.permutation(197*6)[:990].reshape(90,11) for _ in range(15)])
    seq=np.stack([rng.permutation(30)+30*j for j in range(3)])
    slots=np.stack([rng.permutation(6)[:5] for _ in range(15*3*36)]).reshape(15,3,36,5)
    scenes=np.concatenate((slots,np.broadcast_to(np.arange(6),(15,3,36,6))),axis=3)
    return noise,seq,scenes


def construct(waves,style,noise,seq):
    require(waves.shape==(15,6,300,256) and style in STYLES, 'Only the single V pool')
    cell=waves[:,:,:70].mean(2)
    mean=cell.mean(1,keepdims=True)
    if style=='tone':
        shift=.75*(cell-mean)[:,np.arange(90)%6]+radios.tone(mean[:,0],cell-mean,SEQUENCE+2,90)
    else:
        shift=radio_variation.direction(cell,SEQUENCE+1,90,style)
    donor=(waves[:,:,103:]-cell[:,:,None]).reshape(15,197*6,256)
    delta=donor[np.arange(15)[:,None,None],noise]
    virtual=(mean+shift)[:,:,None]+delta
    virtual=virtual/radios.rms(virtual)
    measured=waves[:,:,70:103].reshape(15,6,3,11,256).transpose(0,2,1,3,4)
    return np.concatenate((measured,virtual[:,seq]),axis=2)


def channels(records,order,rx,day,ids,scenes):
    """Exactly one practical channel per V input. Synthetic arms share noise keys."""
    real=order[:,:,70:103].reshape(15,6,3,11).transpose(0,2,1,3)
    labels=np.empty(scenes.shape,dtype=object)
    labels[:,:,:6]=np.asarray(ids)[real]
    labels[:,:,6:]=np.array([f'new-V-{SEQUENCE}-{i}' for i in range(15*3*30*11)]).reshape(15,3,30,11)
    cells=np.broadcast_to(order[:,0,0,None,None,None],scenes.shape).ravel()
    x=radios.packet(records)
    out=np.empty_like(x)
    require(len(set(labels.ravel()))==len(x) and scenes.min()==0 and scenes.max()==5,
            'Missing physical and virtual keys')
    for s,sc in enumerate(SCENES[1:]):
        take=np.flatnonzero(scenes.ravel()==s)
        out[take]=simulate(x,take,rx[cells],day[cells],labels.ravel(),sc)
    return out


def source_loader(root,source,c,tau,extensions,native_only=False):
    paths={'E50':dict(source=str(source),thresholds={'native':tau})}
    for key,ref in extensions.items():
        folder=root/'runs'/ref
        info=inspect(folder,source,SEED,c)
        expected={'native'} if native_only and key in ('repl','brepel') else {'open','native'}
        require(abs(info['initial_tau']-tau)<1e-6 and set(info['thresholds'])==expected,
                'Unmatched source enrollment cutoff')
        thresholds={'native':info['thresholds']['native']} if native_only else info['thresholds']
        paths[key]=dict(source=str(folder),thresholds=thresholds)
    return paths


@torch.no_grad()
def predict(row,extensions=EXTENSIONS,*,native_only=False):
    models=['E50',*extensions]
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
    paths=source_loader(root,source,c,tau,extensions,native_only)
    write(out/'freeze.json',dict(row=row,seed=SEED,models=paths,stages=STAGES,target_reads=0,
          updates=0,U_reads=0,styles=STYLES,references=TAGS,draw=SEQUENCE))
    x,order,rx,day=source_rows(files,c,'V')
    require(order.shape==(15,6,300) and len(x)==27000,'Incorrect source role')
    a=x[order]
    waves=(a[...,0,:]+1j*a[...,1,:]).astype(np.complex128)
    waves/=radios.rms(waves)
    noise,seq,scenes=draw()
    panels={}
    for style in STYLES:
        records=construct(waves,style,noise,seq)
        clean=radios.packet(records[:,:,:,:5])
        received=channels(records,order,rx,day,c['role_ids']['V'],scenes)
        panels[style]=np.concatenate((clean,received))
        print('ROSTER_RADIOS',style,len(received),flush=True)
    for key in models:
        if key!='E50':
            load_tail(reader,Path(paths[key]['source']),source)
        for style,iq in panels.items():
            if key=='E50' or native_only:
                raw,_=native_features(reader,iq)
                fields={'native':array(raw)}
            else:
                raw,other,_=reference_open.extract(reader,iq,'p60b',check=True)
                fields={'native':array(raw),'open':array(other)}
            with (out/f'{key}_{style}.npz').open('xb') as file:
                np.savez(file,**fields)
        print('FROZEN_PREDICTION',key,len(panels),round(perf_counter()-started,2),flush=True)
    write(out/'predicted.json',dict(row=row,models=models,styles=STYLES,stages=STAGES,
          seconds=perf_counter()-started,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def sources():
    """The other four receivers on one of the two non-query dates supply 4 x 5 shots."""
    return np.asarray([[(r*3+(q%3+offset)%3) for r in range(5) if r!=q//3]
                       for q in range(15) for offset in (1,2)])


def similarity(features,tag):
    require(features.shape==(15*3*36*16,160) and np.isfinite(features).all() and tag in TAGS,
            'Incomplete roster output')
    values=unit(features)
    index=15*3*36*5
    mixed=values[index:].reshape(15,3,36,11,160)
    clean=values[:index].reshape(15,3,36,5,160)
    support=clean if tag==TAGS[0] else mixed[:,:,:,:5]
    prototypes=unit(support[sources()].mean((1,4)))
    probes=mixed[np.repeat(np.arange(15),2),:,:,5:].reshape(30,3,216,160)
    return (probes@prototypes.transpose(0,1,3,2)).reshape(30,3,36,6,36)


def metrics(sim,tau):
    """Registration prefix is the only state; queries never enter that state."""
    require(sim.shape==(30,3,36,6,36) and np.isfinite(sim).all(), 'Missing position')
    rows=[]
    last=0
    previous=None
    for n in STAGES:
        all_scores=sim[...,:n]
        peak=all_scores.max(-1)
        pred=all_scores.argmax(-1)
        good=pred[:,:,:n]==np.arange(n)[None,None,:,None]
        passed=peak>=tau
        A=good & passed[:,:,:n]
        lost=good & ~passed[:,:,:n]
        R=~passed[:,:,n:]
        known=peak[:,:,:n].ravel()
        unknown=np.sort(peak[:,:,n:].ravel())
        wins=(np.searchsorted(unknown,known,side='left')+np.searchsorted(unknown,known,side='right'))/(2*len(unknown))
        ar,rr=float(A.mean()),float(R.mean())
        result=dict(n=n,B=float(good.mean()),C=float(passed[:,:,:n].mean()),A=ar,R=rr,
            H=2*ar*rr/(ar+rr) if ar+rr else 0.,loss=float(lost.mean()),
            W=float((~good & passed[:,:,:n]).mean()),auc=float(wins.mean()),
            oscr=float((wins*good.ravel()).mean()),old_A=float(A[:,:,:6].mean()),
            old_loss=float(lost[:,:,:6].mean()),permanent_R=float((~passed[:,:,26:]).mean()),
            known=A.size,unknown=R.size)
        if last:
            post=A[:,:,last:n]
            before=~previous[:,:,last:n]
            result.update(added=post.size,post_A=float(post.mean()),pre_R=float(before.mean()),
                          post_loss=float(lost[:,:,last:n].mean()),joint=float((post&before).mean()))
        rows.append(result)
        previous=passed
        last=n
    return rows


def score(row,models=MODELS):
    out=output(row)
    f=read(out/'freeze.json')
    p=read(out/'predicted.json')
    require(p['row']==row==f['row'] and list(f['models'])==p['models']==models and
            p['styles']==f['styles']==STYLES and p['stages']==f['stages']==STAGES and
            f['updates']==f['target_reads']==f['U_reads']==0, 'Missing frozen model entries')
    results=[]
    for name in models:
        cut=f['models'][name]['thresholds']
        for style in STYLES:
            with np.load(out/f'{name}_{style}.npz',allow_pickle=False) as a:
                require(set(a.files)==set(cut),'Missing readout')
                for key,t in cut.items():
                    for tag in TAGS:
                        rows=metrics(similarity(a[key],tag),t)
                        results.extend(dict(model=name,style=style,readout=key,reference=tag,**r) for r in rows)
        print('AUDITED',name,flush=True)
    write(out/'complete.json',dict(row=row,results=results))
    print('SCORED',row,len(results),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])
