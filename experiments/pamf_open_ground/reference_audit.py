"""Frozen L_s audit. Compare two registrations for exactly the same noisy probes."""
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import boundary, reference_open
from .metrics import threshold
from .new_population import RUNS, inspect, load_tail, output, resolve
from .reinforce import native_features
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, source_rows, write
from .worker import array, SCENES

ROWS={f'reference_{sd}':sd for sd in range(SEED,SEED+3)}
STEPS=5550
MODELS=['E50','repl','p60b']


def validate(cfg):
    require(cfg['rows']==list(ROWS) and cfg['seeds']==ROWS and cfg['source_run']==SOURCE_RUN
            and cfg['continuations']=={str(k):v for k,v in RUNS.items()}
            and cfg['role']=='L_s' and cfg['methods']==MODELS and cfg['episodes']==STEPS
            and cfg['real_seed']==boundary.RADIO_SEED and cfg['stop_epoch_utc']==1798588080
            and cfg['epochs']==cfg['steps']==0,'Expected zero-update paired L_s diagnostic')


def clean_bank(x,order):
    require(order.shape==(15,6,70) and len(x)==6300,'Expected the original L_s only')
    return np.stack([x[order[:,:,slot].ravel()].reshape(15,6,2,5,2,256)
                     for slot in boundary.slots()])


def clean_reference(bank,clean,item):
    s,a,b,g,h,p=item
    support=clean[s,a,:,g].flatten(0,1)
    query=bank[s,b,:,h][:,p.tolist()].flatten(0,1)
    return torch.cat((support,query))


@torch.no_grad()
def predict(row):
    seed=ROWS[row]
    start=perf_counter()
    out=output(row)
    out.mkdir()
    project=Path.cwd().parents[1]
    rt,c,files=ground_context(project)
    parent=project/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{seed}'/'source'
    rt['PAMF_sources']={str(seed):str(parent)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,c,'cuda:0',seed=seed,training_runtime=True)
    x,order,rx,day=source_rows(files,c,'L_s')
    z,v,_=reference_open.extract(reader,x[order.ravel()],'p60b',check=True)
    tau=threshold(array(z).reshape(15,6,70,160))
    open_tau=threshold(array(v).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,open_tau,flush=True)
    thresholds={'E50':tau,'E50_open':open_tau}
    folders={}
    for m in MODELS[1:]:
        run,name=resolve(m,seed)
        folder=project/'runs'/run/name
        info=inspect(folder,parent,seed,c)
        require(abs(tau-info['initial_tau'])<1.e-6,'Wrong E50 source calibration')
        if m=='p60b':
            require(abs(open_tau-info['training_tau'])<1.e-6,'Mismatched training readout')
        thresholds[m]=info['thresholds']['native' if m=='repl' else 'open']
        folders[m]=folder
    write(out/'freeze.json',dict(row=row,seed=seed,updates=0,role='L_s',thresholds=thresholds,
                                 sources={m:str(p) for m,p in folders.items()},target_reads=0,U_truth_read=False))
    noisy=boundary.real_bank(x,order,rx,day,c['role_ids']['L_s'])
    clean=clean_bank(x,order)
    packets=np.stack((noisy,clean)).reshape(-1,2,256)
    for m in MODELS:
        if m!='E50':
            load_tail(reader,folders[m],parent)
        if m=='repl':
            z,_=native_features(reader,packets)
            fields={m:z}
        else:
            z,v,_=reference_open.extract(reader,packets,'p60b')
            fields={'E50':z,'E50_open':v} if m=='E50' else {m:v}
        for field,value in fields.items():
            with (out/(field+'.npy')).open('xb') as f:
                np.save(f,array(value).reshape(2,6,15,6,2,5,160))
        print('FROZEN_PREDICTION',row,m,round(perf_counter()-start,2),flush=True)
    write(out/'predicted.json',dict(row=row,fields=list(thresholds),seconds=perf_counter()-start,updates=0))


def summarize(features,plan,tau):
    bank,clean=features
    observations=[]
    for start in range(0,len(plan),64):
        part=plan[start:start+64]
        same=torch.stack([boundary.pack(bank,item) for item in part])
        cross=torch.stack([clean_reference(bank,clean,item) for item in part])
        require(torch.equal(same[:,30:],cross[:,30:]),'Unpaired noisy probes')
        both=F.normalize(torch.stack((same,cross)),dim=-1)
        centers=F.normalize(both[:,:,:30].reshape(2,len(part),6,5,-1).mean(3),dim=-1)
        s=(both[:,:,30:]@centers.transpose(-1,-2)).reshape(2,len(part),6,3,6)
        genuine=s.diagonal(dim1=2,dim2=4).transpose(-1,-2)
        rival=s.masked_fill(torch.eye(6,dtype=torch.bool)[:,None,:],-torch.inf).amax(-1)
        first=genuine>rival
        unique=(genuine>=tau)&(rival<tau)
        pull=F.softplus(40*(tau-genuine))
        repel=F.softplus(40*(rival-tau))
        observations.append(torch.stack((unique,first,first&(genuine<tau),first&(rival>=tau),
                                          genuine,rival,pull,repel),dim=-1).mean((2,3)))
    x=torch.cat(observations,dim=1).double()
    require(bool(torch.isfinite(x).all()) and torch.allclose(x[:,:,0]+x[:,:,2]+x[:,:,3],x[:,:,1],
            atol=1.e-6),'Invalid score partition')
    scenes=torch.tensor([int(item[0]) for item in plan])
    for i,scene in enumerate(SCENES[1:]):
        mask=scenes==i
        require(int(mask.sum())==925,'Unbalanced reference allocation')
        for j,setting in enumerate(('same','clean')):
            a=x[j,mask].mean(0).tolist()
            yield dict(reference=setting,scene=scene,episodes=int(mask.sum()),
                       **dict(zip(('S','first','below','overlap','genuine','rival','pull','repel'),a)))


def score(row):
    torch.set_num_threads(1)
    out=output(row)
    f=read(out/'freeze.json')
    pred=read(out/'predicted.json')
    require(pred['row']==f['row']==row and f['seed']==ROWS[row] and
            pred['fields']==list(f['thresholds'])==['E50','E50_open','repl','p60b'],
            'Incomplete frozen L predictions')
    plan=boundary.plan(STEPS)
    results=[]
    for m,tau in f['thresholds'].items():
        features=torch.utils.dlpack.from_dlpack(np.load(out/(m+'.npy'),allow_pickle=False))
        require(features.shape==(2,6,15,6,2,5,160),'Wrong training reference pool')
        for calibration,t in [('self',tau)]+([('initial',f['thresholds']['E50_open'])] if m=='p60b' else []):
            results.extend(dict(method=m,seed=ROWS[row],threshold=t,calibration=calibration,**rec)
                           for rec in summarize(features,plan,t))
    write(out/'complete.json',dict(row=row,results=results))
    print('SCORED',row,len(results),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])
