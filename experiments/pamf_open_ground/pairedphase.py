"""Freeze a pair of same-fold ground encoders. Fit a scalar only from L genuine distances."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .centered import check_parent
from .metrics import threshold, paired_scores, unit
from .model import FOLDS
from .phasefix import Canonical
from .scratch import build_model
from .source import SEED, read, write, require, ground_context, source_rows
from .strict import fold_ids
from .worker import extract, array, SCENES

PARENTS={'raw':'20261229-phase1-pamf-kin-wisig-m9-r12','aux':'20261229-phase1-pamf-phasefix-wisig-m9-r14'}
MODE={'dualphase':'phasefix','dualslope':'slopefix','dualboth':'bothfix'}
FIELDS=('native','corrected','light','quarter','equal','balanced')


def mixture(raw,aux,weights):
    if raw.shape!=aux.shape or raw.ndim!=2 or raw.shape[1]!=160:
        raise ValueError('Paired 160-dimensional vectors required')
    yield 'native',raw
    yield 'corrected',aux
    a,b=unit(raw),unit(aux)
    for name in FIELDS[2:]:
        weight=weights[name]
        require(0.<weight<1.,'Invalid fixed view weight')
        yield name,np.concatenate((np.sqrt(1.-weight)*a,np.sqrt(weight)*b),axis=-1).astype('f')


def balance(t0,t1):
    # Equal contributions at the two standalone source 95th percentiles of 1-cosine.
    a,b=1.-t0,1.-t1
    require(min(a,b)>0,'Degenerate calibration distribution')
    return dict(light=.1,quarter=.25,equal=.5,balanced=a/(a+b))


def transitions(base,t0,trial,t1,held):
    pair=np.asarray(held)
    def hits(s,t):
        g=s[pair,:,pair]
        other=np.where(pair[:,None,None]==np.arange(6),-np.inf,s[pair]).max(-1)
        return np.stack(((g>=t)&(other<t),g>other))
    gain=np.zeros(2,dtype=int)
    lost=np.zeros(2,dtype=int)
    count=0
    for (d,e,x),(r,q,y) in zip(paired_scores(base,held_rx=True),paired_scores(trial,held_rx=True),strict=True):
        require(d==r and e==q,'Unpaired validation domains')
        a,b=hits(x,t0),hits(y,t1)
        gain+=(b&~a).sum((1,2))
        lost+=(a&~b).sum((1,2))
        count+=a[0].size
    return dict(comparisons=int(count),saved=int(gain[0]),lost=int(lost[0]),
                corrected_rank=int(gain[1]),lost_rank=int(lost[1]))


def load(folder,row,mode,rt,seen,held,train):
    prior=read(folder/'freeze.json')
    check_parent(prior,row,held,seen)
    require(prior.get('phase_mode')==mode,'Incorrect phase correction')
    model=build_model(dict(base_release=rt['phase1_release'],frozen_sources=rt['frozen_sources']),SEED)
    if mode is not None:
        model=Canonical(model,mode)
    model.load_state_dict(torch.load(folder/'source.pt',weights_only=True,map_location='cpu'),strict=True)
    model=model.cuda().eval().requires_grad_(False)
    torch.set_num_threads(1)
    z=array(extract(model,train,True)[1])
    tau=threshold(z.reshape(12,4,70,160))
    require(abs(tau-prior['thresholds']['native'])<1.e-5,'Prior threshold replay differs')
    return z,tau


def run(row):
    token,fold=row.split('_')
    mode=MODE[token]
    root=Path.cwd()
    project=root.parents[1]
    run=project/'runs'/root.name.removesuffix('-release')
    cfg=read('configs/pamf_transfer_15.json')
    require(cfg['run_id']==run.name and cfg['parents']==PARENTS,'Unexpected source pairing')
    out=run/row
    out.mkdir()
    rt,c,files=ground_context(project)
    x,order,_,_=source_rows(files,c,'L_s')
    held=FOLDS[fold]
    seen,ix=fold_ids(order,held)
    tic=perf_counter()
    names=('kinrand_'+fold,mode+'_'+fold)
    a,b=[run.parent/rid/name for rid,name in zip((PARENTS['raw'],PARENTS['aux']),names)]
    for folder in (a,b):
        require(read(folder.parent/'status.json')['complete'] and len(read(folder/'predicted.json')['views'])==7,
                'Missing frozen parent predictions')
    z,t0=load(a,names[0],None,rt,seen,held,x[ix.ravel()])
    u,t1=load(b,names[1],mode,rt,seen,held,x[ix.ravel()])
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),t0,t1,flush=True)
    weights=balance(t0,t1)
    tau={k:threshold(v.reshape(12,4,70,-1)) for k,v in mixture(z,u,weights)}
    write(out/'freeze.json',dict(row=row,seed=SEED,trained=seen,held=held,rx_train=[1,3,4,6],rx_held=8,
        parents=PARENTS,parent_rows=names,init='pairedphase',prior_checkpoint_reads=2,observations=3360,
        epochs=0,updates=0,thresholds=tau,weights=weights,phase_mode=mode,
        train_s=perf_counter()-tic,U_reads=0,target_reads=0))
    print('FROZEN',row,weights,flush=True)
    records=[]
    # Frozen same-record vectors only. Validation labels and probe outcomes are scored separately.
    for scene in SCENES:
        with np.load(a/(scene+'.npz'),allow_pickle=False) as orig,np.load(b/(scene+'.npz'),allow_pickle=False) as corr:
            ids=orig['ids']
            require(len(ids)==(27000 if scene=='clean' else 1800) and len(set(ids))==len(ids)
                    and np.array_equal(ids,corr['ids']),'Mismatched record order')
            values=dict(mixture(orig['native'],corr['native'],weights))
            with (out/(scene+'.npz')).open('xb') as f:
                np.savez(f,ids=ids,pred=orig['pred'],**values)
        records.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-tic,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=records,validation_updates=0,
        classification='original R12 joint head reused without change',seconds=perf_counter()-tic,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])
