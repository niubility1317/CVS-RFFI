"""Assess disjoint packet positions and two withheld radios in every source fold."""
from itertools import combinations
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import radio_realism as audit, radio_variation as varied
from .metrics import unit, threshold
from .reinforce import native_features
from .new_population import output
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

ROWS = ['four_to_two']
FOLDS = list(combinations(range(6),2))
NEW = ["phaseSpread","oneTap","twoTap"]
ARMS = ['real','copy','tone','emp','isotropic'] + NEW
START = 2026127400
N = 8
PAIR_FIELDS = ('gap_iq','gap_stf','gap_tail','repeat_gap')


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='V' and c['model_seed']==SEED
            and c['rows']==ROWS and c['arms']==ARMS and c['draw']==START and c['replicas']==N
            and c['epochs']==c['steps']==0 and c['held']==list(map(list,FOLDS))
            and c['positions']==[255,300] and c['scenes']==list(SCENES),
            'Expected the 15 leave-two-out folds using the last 45 source positions only')


def make(known,seed):
    require(known.shape==(15,4,45,256),'Expected only four reference identities')
    cell=known[:,:,5:33].mean(2)
    common=cell.mean(1,keepdims=True)
    tx=cell-common
    owner=np.arange(N)%4
    directions=dict(tone=.75*tx[:,owner]+audit.tone(common[:,0],tx,seed+1,N),
                    emp=audit.coeff(4,N,seed)@tx, isotropic=audit.coeff(4,N,seed,True)@tx)
    directions.update({method:varied.direction(cell,seed,N,method) for method in NEW})
    rng=np.random.default_rng(seed+2)
    ix=np.stack([rng.permutation(48).reshape(N,6) for _ in range(15)])
    noise=(known[:,:,33:]-cell[:,:,None]).reshape(15,48,256)[np.arange(15)[:,None,None],ix]
    cases={'copy':known[:,:,33:].reshape(15,4,2,6,256).transpose(0,2,1,3,4).reshape(15,N,6,256)}
    for arm,delta in directions.items():
        x=(common+delta)[:,:,None]+noise
        cases[arm]=(x/audit.rms(x)).astype(np.complex64)
    return cases


def pair_fields(z):
    # In each consecutive pair, one radio from each side of the held pair.
    mean=z[:,:,:5].mean(2)
    gap=mean[:,0::2]-mean[:,1::2]
    basis,_=audit.fields(START,1)
    stf=gap[...,20:180]@basis[20:180].conj()/160
    a,b=np.asarray(audit.PAIRS).T
    norm=gap/np.linalg.norm(gap,axis=-1,keepdims=True).clip(1e-12)
    cross=(norm[a]*norm[b].conj()).sum(-1).real.mean(0)
    return np.stack([audit.rms(t).mean((0,2)) for t in (gap,stf,gap[...,200:])]+[cross],-1)


def two_real(z):
    require(z.shape==(15,2,45,256),'Expected two withheld V transmitters')
    return z[:,:,:24].reshape(15,2,4,6,256).transpose(0,2,1,3,4).reshape(15,N,6,256)


@torch.no_grad()
def predict(row,arms=ARMS,maker=make,position=(255,300),draw=START,reuse=None):
    clock=perf_counter()
    out=output(row)
    out.mkdir()
    root=Path.cwd().parents[1]
    rt,c,files=ground_context(root)
    src=root/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{SEED}'/'source'
    rt['PAMF_sources']={str(SEED):str(src)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,c,'cuda:0',SEED,training_runtime=True)
    x,order,_,_=source_rows(files,c,'L_s')
    raw,_=native_features(reader,x[order.ravel()])
    tau=threshold(array(raw).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    write(out/'freeze.json',dict(row=row,seed=SEED,model=SOURCE_RUN,tau=tau,updates=0,
          target_reads=0,U_reads=0,arms=arms,folds=FOLDS,draw=draw,positions=position))
    x,order,rx,day=source_rows(files,c,'V')
    require(order.shape==(15,6,300),'Expected original source V positions')
    ix=order[:,:,slice(*position)]
    a=x[ix]
    waves=a[...,0,:]+1j*a[...,1,:]
    waves=waves/audit.rms(waves)
    for j,held in enumerate(FOLDS):
        keep=[k for k in range(6) if k not in held]
        known=waves[:,keep].astype(np.complex128)
        data=maker(known,draw+j*10)
        data['real']=two_real(waves[:,list(held)])
        ids=ix[:,list(held),5:24:6].transpose(0,2,1).reshape(-1)
        require(len(ids)==len(np.unique(ids))==15*N, 'Real packet pairing changed')
        five=known[:,:,:5]
        centers=unit(audit.unit_features(reader,five).mean(2))
        sess=np.repeat(ix[:,keep[0],0],N)
        keys=[f'pair-V-{j}-{i}' for i in range(15*N)]
        for arm in arms:
            if reuse and arm in reuse:
                import shutil
                name=f'pair{j}_{arm}.npz'
                shutil.copyfile(reuse[arm]/name,out/name)
                continue
            z=data[arm]
            stats=audit.describe(five,z)
            pair=pair_fields(z)
            own=unit(audit.unit_features(reader,z[:,:,:5]).mean(2))
            probes=z[:,:,5]
            query=[audit.unit_features(reader,probes)]
            inputs=(rx[ids],day[ids],[c['role_ids']['V'][i] for i in ids]) if arm=='real' else (rx[sess],day[sess],keys)
            for scene in SCENES[1:]:
                y=simulate(audit.packet(probes),range(15*N),*inputs,scene)
                feat,_=native_features(reader,y)
                query.append(unit(array(feat)).reshape(15,N,160))
            with (out/f'pair{j}_{arm}.npz').open('xb') as f:
                np.savez(f,stats=stats,pair=pair,centers=centers,own=own,query=np.stack(query))
        print('FROZEN_PREDICTION',row,j,len(arms),round(perf_counter()-clock,2),flush=True)
    write(out/'predicted.json',dict(row=row,arms=arms,scenes=SCENES,folds=FOLDS,
          seconds=perf_counter()-clock,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def difference(x,y,fields):
    x=x.reshape(-1,len(fields))
    y=y.reshape(-1,len(fields))
    scale=np.array([1 if 'repeat' in k or k=='outside' else np.sqrt(np.mean(y[:,i]**2))
                    for i,k in enumerate(fields)])
    require(x.shape==y.shape and np.all(scale>1e-10),'Unbalanced radio summary')
    gap=abs(np.sort(x,0)-np.sort(y,0)).mean(0)/scale
    return dict(zip(fields,gap.tolist())),float(gap.mean())


def score(row,arms=ARMS):
    out=output(row)
    f=read(out/'freeze.json')
    p=read(out/'predicted.json')
    require(f['row']==p['row']==row and p['scenes']==list(SCENES) and
            p['arms']==f['arms']==arms and f['folds']==p['folds']==list(map(list,FOLDS))
            and f['updates']==f['target_reads']==f['U_reads']==0,'Incomplete predictions')
    left,right=np.array(audit.PAIRS).T
    tau=f['tau']
    dist={}
    decisions=[]
    omissions=[]
    for arm in arms:
        signal=[]
        pairs=[]
        for j,held in enumerate(FOLDS):
            with np.load(out/f'pair{j}_{arm}.npz',allow_pickle=False) as data:
                require(all(np.isfinite(v).all() for v in data.values()),'Invalid prediction')
                signal.append(data['stats'])
                pairs.append(data['pair'])
                own=data['own'][left]
                alt=own[:,np.arange(N)^1]
                queries=data['query']
                gallery=data['centers'][left]
            require(queries.shape==(7,15,N,160) and gallery.shape==(120,4,160),'Missing pair conditions')
            for s,scene in enumerate(SCENES):
                q=queries[s][right]
                pos=(own*q).sum(-1)
                decoy=(alt*q).sum(-1)
                rival=np.maximum(decoy,(q@gallery.transpose(0,2,1)).max(-1))
                acc=(pos>rival)&(pos>=tau)
                reject=rival<tau
                decisions.append(dict(arm=arm,pair=j,scene=scene,A=float(acc.mean()),R=float(reject.mean()),
                    both=float((acc&reject).mean()),lost=float(((pos>rival)&~acc).mean()),
                    nearest=float((pos>decoy).mean()),correct=float((pos>rival).mean())))
        u,v=np.array(signal),np.array(pairs)
        require(u.shape==(15,N,9) and v.shape==(15,N//2,4),'Incomplete fold statistics')
        if arm=='real':
            ru,rv=u,v
        gu,du=difference(u,ru,audit.FIELDS)
        gv,dv=difference(v,rv,PAIR_FIELDS)
        dist[arm]=dict(individual=du,pairs=dv,distance=.5*(du+dv),gaps=dict(**gu,**gv),
            means=dict(**dict(zip(audit.FIELDS,u.mean((0,1)).tolist())),**dict(zip(PAIR_FIELDS,v.mean((0,1)).tolist()))))
        for n in range(6):
            # Omit every fold with this held transmitter in the measured comparison.
            take=[k for k,h in enumerate(FOLDS) if n not in h]
            su=difference(u[take],ru[take],audit.FIELDS)[1]
            sv=difference(v[take],rv[take],PAIR_FIELDS)[1]
            omissions.append(dict(arm=arm,omitted=n,distance=.5*(su+sv)))
        print('AUDITED',arm,du,dv,flush=True)
    write(out/'complete.json',dict(row=row,distances=dist,discrimination=decisions,leave_fold=omissions))
    print('SCORED',row,len(decisions),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])
