"""Registration-only member calibration on disjoint reference blocks and actual arrivals."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import STAGES,POSITION,panel,check,original,support,published
from . import budget_blocks as blocks, budget_replay as replay
from .budget_robust import PARENTS
from .budget_density import train,apply
from .budget_episode import omit

PRIMARY='chronological'
ARMS=(PRIMARY,'actual_arrival','delete_one','clock_only','all_names','consensus',
      'stability','two_votes','no_episode','static','anchor_lr')
VERSION='authorized-arrival-v1'


def block_rows(y,b):
    return np.flatnonzero(np.arange(len(y))%20//5!=b)


def reserve(root,out,folder,b,sids):
    """Hold out every probe used for calibration from the whole fitted sub-gallery."""
    names=[]
    ids=[]
    obs=[]
    for n,sid in zip(STAGES,sids,strict=True):
        t=perf_counter()
        old=len(names)
        with np.load(root/f'enrollment-{n}.npz',allow_pickle=False) as f:
            names+=f['names'].tolist()
            ids+=f['ids'].tolist()
            obs.append(tuple(f[k] for k in ('f','h','x')))
        probes=block_rows(ids,b)
        bank,model=blocks.load_block(folder,n)
        require(tuple(names)==bank.names and np.array_equal(np.array(ids)[blocks.block_ids(n,b)],bank.ids)
                and not set(np.array(ids)[probes])&set(bank.ids),'Probe present in own registration')
        data=tuple(np.concatenate(v)[probes] for v in zip(*obs,strict=True))
        def score(bank,model,v):
            return np.concatenate([blocks.score_block(bank,model,*(u[j:j+64] for u in v))
                                   for j in range(0,len(v[0]),64)])
        known=score(bank,model,data)
        # The new registrations are available now. Evaluate them on the previous immutable state.
        if old:
            prev,history=blocks.load_block(folder,old)
            require(prev.names==bank.names[:old] and prev.ids==bank.ids[:old*5],
                    'Foreign pre-enrollment state')
            unknown=score(prev,history,tuple(v[probes>=old*20] for v in data))
        else:
            unknown=np.empty((0,0,2))
        with (out/f'oob-{b}-{n}.npz').open('xb') as stream:
            np.savez(stream,ids=np.asarray(ids)[probes],sid=sid,known=known,novel=unknown)
        print('OUT_OF_BLOCK',n,b,len(known),len(unknown),perf_counter()-t,flush=True)


def merge(out,n,sid,ids,old):
    known=np.zeros((n*20,n,4,2))
    unknown=np.zeros(((n-old)*20,old,4,2)) if old else np.empty((0,0,4,2))
    for b in range(4):
        p=block_rows(ids,b)
        with np.load(out/f'oob-{b}-{n}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and np.array_equal(f['ids'],np.array(ids)[p]),'Changed trial IDs')
            known[p,:,b]=f['known']
            if old:
                unknown[p[p>=old*20]-old*20,:,b]=f['novel']
    def drop(x):
        rows=np.arange(len(x))
        keep=np.arange(4)[None]!=(rows%20//5)[:,None]
        return x.transpose(0,2,1,3)[keep].reshape(len(x),3,x.shape[1],2).transpose(0,2,1,3)
    return drop(known),drop(unknown) if old else None


def consensus(s):
    mean=s.mean(2)
    best=mean.max(1)
    top=s.max(1)
    named=s[np.arange(len(s)),mean.argmax(1)]
    centered=s-s.mean(1,keepdims=True)
    scale=np.sqrt((centered**2).mean(1,keepdims=True)+1.e-6)
    probs=softmax(centered/scale,axis=1)
    terms=[]
    for i,j in ((0,1),(0,2),(1,2)):
        terms.append((probs[:,:,i]*probs[:,:,j]).sum(1)*s.shape[1])
    shared=(probs.prod(2)).sum(1)*s.shape[1]**2
    return np.column_stack((best,named.std(1),named.min(1),top.mean(1)-best,
                            mean.std(1),best-mean.mean(1),np.sort(mean,axis=1)[:,-2],
                            np.log(np.stack(terms).mean(0).clip(1.e-8)),np.log(shared.clip(1.e-8))))


def stats(x):
    require(x.ndim==4 and x.shape[2:]==(3,2) and np.isfinite(x).all(),'Need a matched three-block trial')
    a=consensus(x.sum(3))
    return np.column_stack((a,consensus(x[:,:,:,0]),consensus(x[:,:,:,1])))


def fit_pair(a,b):
    return train(np.concatenate((a,b)),np.r_[np.ones(len(a)),np.zeros(len(b))])


def fit_states(out,table):
    positive=[]
    negative=[]
    old=0
    previous=None
    for n,sid,names,ids in table:
        known,arrival=merge(out,n,sid,ids,old)
        y=np.arange(n*20)//20
        wrong=(y+1+np.arange(len(y))%(n-1))%n
        pos=stats(omit(known,wrong))
        neg=stats(omit(known,y))
        control=fit_pair(pos,neg)
        if old:
            # Equalize the number of positive and negative rows contributed by each arrival wave.
            ix=(np.arange(len(arrival))*len(previous)//len(arrival))
            positive.append(previous[ix])
            negative.append(stats(arrival))
            genuine=fit_pair(np.concatenate(positive),np.concatenate(negative))
        else:
            genuine=control.copy()
        previous=stats(known)
        file=out/f'osr-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,format=VERSION,names=names,ids=ids,control=control,real=genuine,
                     counts=[len(x) for x in negative])
        old=n
        print('CALIBRATED',n,len(known),sum(map(len,negative)),flush=True)

@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    control: np.ndarray
    real: np.ndarray

    @classmethod
    def load(cls,path,names,ids):
        with np.load(path,allow_pickle=False) as f:
            require(str(f['format'])==VERSION and tuple(names)==tuple(f['names'])
                    and tuple(ids)==tuple(f['ids']) and len(ids)==20*len(names)
                    and int(sum(f['counts']))==20*(len(names)-6),'Unexpected arrival history')
            return cls(tuple(names),tuple(ids),f['control'],f['real'])

    def score(self,x,p,a,base,epis):
        n=len(self.names)
        require(x.shape==(len(p),n,4,2) and np.all((p>=0)&(p<n)) and np.all((a>=0)&(a<n)),
                'Wrong roster for verification')
        triples=np.stack([stats(np.delete(x,b,axis=2)) for b in range(4)],axis=1)
        control=apply(triples,self.control).mean(1)
        genuine=apply(triples,self.real).mean(1)
        blend=((n-6)*genuine+6*control)/n
        delta=np.tanh(.5*blend)
        r=x.sum(3)
        loc=np.arange(len(r))
        selected=r[loc,p]
        mu=r.mean(2)
        # This is an additive membership correction. It does not issue a new name.
        mean=mu[loc,p]
        require(np.allclose(mean+np.tanh(.5*epis),base,atol=1.e-7),'Stale prior margin')
        out=np.column_stack((base+delta,base+np.tanh(.5*genuine),base+np.tanh(.5*control),
            x[loc,p,:,1].mean(1)+delta,mu.max(1)+np.tanh(.5*epis)+delta,blend,
            base-selected.std(1)/2+delta,base+.5*delta,mean+delta,base,
            mu[loc,a]+np.tanh(.5*epis)+delta))
        return out,np.column_stack((blend,control,genuine))


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_oob' and c['replay']==panel(c)
            and c['block_run']==PARENTS[panel(c)],'Wrong registration block release')
    d=root.parent/c['block_run']/'osr'
    meta=read(d/'complete.json')
    require(meta['upstream']==panel(c) and meta['run']==c['block_run'] and meta['space']==POSITION
            and meta['primary']==blocks.PRIMARY and [r['sid'] for r in meta['stages']]==c['splits'],
            'Mismatched upstream states')
    paths=[Path(v) for v in meta['paths']]
    require(len(paths)==4,'All enrollment blocks required')
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    names=[]
    ids=[]
    table=[]
    for n,sid,tx,token,y,x in support(root.parent,c):
        names+=tx
        ids+=token.tolist()
        with np.load(d/f'enrollment-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],token) and f['names'].tolist()==tx and
                    np.array_equal(f['x'][:,-512:],x.reshape(len(x),512)),'Wrong registration data')
        table.append((n,sid,tuple(names),tuple(ids)))
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as workers:
        jobs=[workers.submit(reserve,d,out,p,b,c['splits']) for b,p in enumerate(paths)]
        for job in jobs:
            job.result()
    fit_states(out,table)
    fit_s=perf_counter()-tick
    print('SUPPORT_CALIBRATION_FROZEN',fit_s,flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        keys=f['ids']
        require(set(f)=={'ids','iq'} and len(set(keys))==len(keys) and not set(keys)&set(ids),
                'Wrong query role')
    rows=[]
    for n,sid,tx,tokens in table:
        file=out/f'osr-{n}.npz'
        model=Detector.load(file,tx,tokens)
        parts=blocks.at_stage(paths,model,n,keys)
        with np.load(d/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],keys) and tuple(f['names'])==tx
                    and tuple(f['support_ids'])==tokens and str(f['sid'])==sid
                    and f['arms'][0]==blocks.PRIMARY,'Changed probe or enrollment order')
            p,a,base,ep=f['pred'],f['anchor'],f['scores'][:,0],f['episode_score']
        t=perf_counter()
        single=model.score(parts[:1],p[:1],a[:1],base[:1],ep[:1])[0]
        start=perf_counter()
        result,info=model.score(parts,p,a,base,ep)
        duration=perf_counter()-start
        require(np.isfinite(result).all() and np.allclose(result[:1],single),'Cross-packet coupling')
        with (out/f'pred-{n}.npz').open('xb') as stream:
            np.savez(stream,names=tx,ids=keys,sid=sid,support_ids=tokens,arms=ARMS,
                     pred=p,anchor=a,scores=result,trial_logits=info)
        rows.append(dict(n=n,sid=sid,count=len(tokens),detector_s=duration,B1_detector_s=start-t,
                         detector_bytes=file.stat().st_size,real_impostors=20*(n-6)))
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(keys),stages=rows,upstream=panel(c),base=c['block_run'],fit_s=fit_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
