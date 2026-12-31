"""Leave one transmitter out of construction. All generator inputs are five V identities."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import outsiders
from .metrics import threshold, unit
from .new_population import output
from .reinforce import native_features
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

ROWS = ['five_to_one']
ARMS = ["real","copy","tone","emp","parent","isotropic","stable","gain","escape25","escape60","escape100"]
DRAW = 2026127272
N = 30
D = 15
FIELDS = ('iq_scatter', 'iq_radius', 'iq_nearest', 'iq_repeat',
          'stf_scatter', 'stf_radius', 'stf_nearest', 'stf_repeat', 'outside')
PAIRS = [(a,b) for a in range(D) for b in range(D) if a//3!=b//3 and a%3!=b%3]


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='V' and c['model_seed']==SEED
            and c['rows']==ROWS and c['arms']==ARMS and c['draw']==DRAW and c['replicas']==N
            and c['epochs']==c['steps']==0 and c['held']==list(range(6))
            and c['scenes']==list(SCENES), 'Expected all six ground-only folds and diagnostic arms')


def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2,axis=-1,keepdims=True)).clip(1e-12)


def packet(x):
    return np.stack([x.real,x.imag],axis=-2).astype(np.float32).reshape(-1,2,256)


def fields(seed, n):
    bins, code = outsiders.profiles(n,seed)
    phase = 2*np.pi/80*np.arange(200)[:,None]*bins[None]
    return np.exp(1j*phase),code


def coeff(k,n,seed,isotropic=False):
    rng=np.random.default_rng(seed)
    owner=np.eye(k)[np.arange(n)%k]
    basis=np.ones_like(owner) if isotropic else (1.-owner)
    raw=rng.standard_normal((n,k))*basis
    raw-=basis*raw.sum(1,keepdims=True)/basis.sum(1,keepdims=True)
    raw/=np.linalg.norm(raw,axis=1,keepdims=True)
    anchor=0. if isotropic else .75
    return anchor*(owner-1./k) + np.sqrt((1-anchor**2)*(k-1)/k)*raw


def tone(center, tx, seed, n):
    basis,code=fields(seed,n)
    window=np.minimum(np.arange(200),np.arange(199,-1,-1)).clip(0,20)/20
    project=basis[20:180].conj()/160
    tones=center[:,20:180]@project
    original=(tx[:,:,20:180]@project)@basis.T*window
    scale=np.sqrt(np.mean(np.sum(abs(original)**2,axis=-1)/256))
    waves=(code[None]*tones[:,None])@basis.T*window
    waves=np.pad(waves,((0,0),(0,0),(0,56)))
    return scale*waves/rms(waves)


def perpendicular(x, tx):
    # Real-linear fingerprint space, including I and Q. At most K-1 independent axes.
    basis=tx[:,:-1]
    gram=(basis@basis.conj().transpose(0,2,1)).real
    coef=(x@basis.conj().transpose(0,2,1)).real@np.linalg.pinv(gram,rcond=1e-7)
    return x-coef@basis


def directions(cells,seed,n):
    """Keep the same coefficients and physical response over all receiver/day conditions."""
    d,k,t=cells.shape
    require((d,t)==(D,256) and k in (5,6) and n%k==0, 'Invalid measured radio bank')
    parent=np.arange(n)%k
    center=cells.mean(1)
    tx=cells-center[:,None]
    emp=coeff(k,n,seed)@tx
    phys=tone(center,tx,seed+1,n)
    off=perpendicular(phys,tx)
    ax=off/rms(off)*rms(emp)
    base=center.mean(0)
    transfer=(center@base.conj())/np.vdot(base,base).real
    require(np.min(abs(transfer))>1e-4 and np.min(rms(off))>1e-8,'Unobservable preamble')
    stable=transfer[:,None,None]*(emp/transfer[:,None,None]).mean(0)
    choices={'tone':.75*tx[:,parent]+phys,'emp':emp,
             'isotropic':coeff(k,n,seed,True)@tx,'stable':.5*(stable+emp)}
    for p in (25,60,100):
        choices['escape'+str(p)]=np.sqrt(1-p/100)*emp+np.sqrt(p/100)*ax
    return center[:,None],choices


def construct(known,seed):
    """No held transmitter in this interface, including residuals and hardware scale."""
    require(known.shape==(D,5,300,256),'Five allowed V identities required')
    # 0:5 stay untouched for the genuine comparison gallery. 5:75 are episode centers.
    cell=known[:,:,5:75].mean(2)
    center,delta=directions(cell,seed,N)
    parent=np.arange(N)%5
    rng=np.random.default_rng(seed+2)
    # One disjoint draw per packet within each arm, all 180 donors different per cell.
    take=np.stack([rng.permutation(5*180)[:N*6].reshape(N,6) for _ in range(D)])
    pool=known[:,:,75:255]-cell[:,:,None]
    broad=pool.reshape(D,900,256)[np.arange(D)[:,None,None],take]
    take_parent=np.stack([[rng.permutation(180)[:36].reshape(6,6) for _ in range(5)] for _ in range(D)])
    parent_ix=take_parent[:,parent,np.arange(N)//5]
    copy=known[np.arange(D)[:,None,None],parent[None,:,None],75+parent_ix]
    noise=copy-cell[:,parent,None]
    new=center+delta['emp']
    wave=cell[:,parent,None]
    gain=(copy*wave.conj()).sum(-1,keepdims=True)/np.sum(abs(wave)**2,-1,keepdims=True)
    cases={name:(center+d)[:,:,None]+broad for name,d in delta.items()}
    cases.update(copy=copy,parent=new[:,:,None]+noise,gain=copy+gain*(new[:,:,None]-wave))
    return {name: (z/rms(z)).astype(np.complex64) for name,z in cases.items()}


def describe(five,x):
    """30 *sets* for the held TX, 30 IDs per synthetic fold. No fitted model in these distances."""
    result={}
    left,right=np.array(PAIRS).T
    basis,_=fields(DRAW,1)
    basis=basis[20:180].conj()/160
    for name,view in (('iq',lambda z:z),('stf',lambda z:z[...,20:180]@basis)):
        known=view(five).mean(2)
        # Sample-count matched centroids with five supports per TX in both arms.
        data=view(x[:,:,:5])
        mean=data.mean(2)
        delta=mean-known.mean(1,keepdims=True)
        delta_unit=delta/np.linalg.norm(delta,axis=-1,keepdims=True).clip(1e-12)
        repeat=(delta_unit[left]*delta_unit[right].conj()).real.sum(-1)
        distance=np.stack([rms(mean-y[:,None])[...,0] for y in known.transpose(1,0,2)],-1)
        result[name+'_scatter']=rms(data-mean[:,:,None]).mean((0,2,3))
        result[name+'_radius']=rms(delta).mean((0,2))
        result[name+'_nearest']=distance.min(2).mean(0)
        result[name+'_repeat']=repeat.mean(0)
        if name=='iq':
            tx=known-known.mean(1,keepdims=True)
            result['outside']=(rms(perpendicular(delta,tx))/rms(delta)).mean((0,2))
    return np.stack([result[k] for k in FIELDS],axis=-1)


def unit_features(reader,z):
    raw,_=native_features(reader,packet(z))
    return unit(array(raw)).reshape(*z.shape[:-1],160)


@torch.no_grad()
def predict(row, arms=ARMS, builder=construct, parent=None, reused=()):
    begin=perf_counter()
    root=Path.cwd().parents[1]
    out=output(row)
    out.mkdir()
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
    write(out/'freeze.json',dict(row=row,seed=SEED,model=SOURCE_RUN,tau=tau,
          updates=0,target_reads=0,U_reads=0,arms=arms,folds=6,draw=DRAW,baseline=parent,reused=list(reused)))
    x,order,rx,day=source_rows(files,c,'V')
    a=x[order]
    waves=a[...,0,:]+1j*a[...,1,:]
    waves=waves/rms(waves)
    require(waves.shape==(15,6,300,256),'Only V can enter the diagnostic')
    for held in range(6):
        kept=[k for k in range(6) if k!=held]
        known=waves[:,kept].astype(np.complex128)
        radios=builder(known,DRAW+10*held)
        if 'real' not in reused:
            radios['real']=waves[:,held,75:255].reshape(D,N,6,256)
        require(set(radios)==set(arms)-set(reused),'Incomplete generator arms')
        five=known[:,:,:5]
        real_centers=unit(unit_features(reader,five).mean(2))
        idx=order[:,held,80:255:6].ravel()
        require(len(idx)==D*N and len(np.unique(idx))==D*N, 'Incorrect held probe count')
        # Session metadata is public. Generator arms share channel draws, not held IQ or IDs.
        sess=np.repeat(order[:,kept[0],0],N)
        keys=[f'virtual-V-{held}-{i}' for i in range(D*N)]
        for name in arms:
            if name in reused:
                continue
            z=radios[name]
            stats=describe(five,z)
            own=unit(unit_features(reader,z[:,:,:5]).mean(2))
            probes=z[:,:,5]
            q=[unit_features(reader,probes)]
            for scene in SCENES[1:]:
                iq=packet(probes)
                if name=='real':
                    inputs=(rx[idx],day[idx],[c['role_ids']['V'][i] for i in idx])
                else:
                    inputs=(rx[sess],day[sess],keys)
                y=simulate(iq,range(D*N),*inputs,scene)
                feat,_=native_features(reader,y)
                q.append(unit(array(feat)).reshape(D,N,160))
            with (out/f'fold{held}_{name}.npz').open('xb') as f:
                np.savez(f,stats=stats,registered=real_centers,own=own,queries=np.stack(q))
        print('FROZEN_PREDICTION',row,held,len(radios),round(perf_counter()-begin,2),flush=True)
    write(out/'predicted.json',dict(row=row,arms=arms,scenes=SCENES,folds=6,
          seconds=perf_counter()-begin,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def compare(stats,truth):
    """Matched balanced quantiles. Normalize amplitudes using the held real RMS."""
    require(stats.shape==truth.shape and stats.shape in ((6,N,len(FIELDS)),(5,N,len(FIELDS))) and
            np.isfinite(stats).all() and np.isfinite(truth).all(),'Incomplete arm')
    ref=truth.reshape(-1,len(FIELDS))
    obs=stats.reshape(-1,len(FIELDS))
    norm=np.array([1 if ('repeat' in k or k=='outside') else np.sqrt(np.mean(ref[:,i]**2))
                   for i,k in enumerate(FIELDS)])
    require(np.all(norm>1e-12),'Invalid hidden-TX scale')
    distances=np.abs(np.sort(obs,0)-np.sort(ref,0)).mean(0)/norm
    return dict(zip(FIELDS,distances.tolist())),float(distances.mean())


def score(row, arms=ARMS, parent=None, reused=()):
    out=output(row)
    f=read(out/'freeze.json')
    p=read(out/'predicted.json')
    require(f['row']==p['row']==row and p['scenes']==list(SCENES) and
            p['arms']==f['arms']==arms and f['folds']==p['folds']==6 and
            f['baseline']==parent and f['reused']==list(reused) and
            f['updates']==f['target_reads']==f['U_reads']==0,'Incomplete radio diagnostic')
    tau=f['tau']
    left,right=np.array(PAIRS).T
    distances={}
    readings=[]
    per_fold=[]
    if parent:
        prior=out.parents[1]/parent/ROWS[0]
        first=read(prior/'freeze.json')
        done=read(prior/'predicted.json')
        require(all(first[k]==f[k] for k in ('draw','seed','model','folds')) and
                abs(first['tau']-tau)<1e-6 and done['scenes']==p['scenes'] and
                set(reused)<=set(done['arms']), 'Mismatched control predictions')
    for name in arms:
        folder=prior if name in reused else out
        stats=[]
        for held in range(6):
            with np.load(folder/f'fold{held}_{name}.npz',allow_pickle=False) as z:
                ref,own,q=z['registered'],z['own'],z['queries']
                stats.append(z['stats'])
            require(ref.shape==(D,5,160) and own.shape==(D,N,160) and q.shape==(7,D,N,160)
                    and all(np.isfinite(a).all() for a in (ref,own,q)),'Invalid features')
            for i,sc in enumerate(SCENES):
                good=(own[left]*q[i,right]).sum(-1)
                rival=(q[i,right]@ref[left].transpose(0,2,1)).max(-1)
                acc=(good>rival)&(good>=tau)
                reject=rival<tau
                readings.append(dict(arm=name,held=held,scene=sc,correct=float((good>rival).mean()),
                    A=float(acc.mean()),R=float(reject.mean()),both=float((acc&reject).mean()),
                    lost=float(((good>rival)&~acc).mean()),own=float(good.mean()),rival=float(rival.mean())))
        stats=np.stack(stats)
        if name=='real':
            real=stats
        gaps,dist=compare(stats,real)
        distances[name]=dict(distance=dist,gaps=gaps,means=dict(zip(FIELDS,stats.mean((0,1)).tolist())))
        for j in range(6):
            use=np.arange(6)!=j
            _,gap=compare(stats[use],real[use])
            per_fold.append(dict(arm=name,omitted=j,distance=gap))
        print('AUDITED',name,dist,flush=True)
    write(out/'complete.json',dict(row=row,distances=distances,discrimination=readings,leave_fold=per_fold))
    print('SCORED',row,len(readings),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])
