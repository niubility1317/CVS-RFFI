"""Open-set ranking under observable quality variation, entirely inside the current support."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import six_response as six, budget_replay as replay, budget_episode as episode
from .budget_interface import FIRST,POSITION,STAGES,panel,published,check,support,original
from .budget_density import train,apply
from .oscillator_verifier import measure

PRIMARY='robust_corrected'
ARMS=(PRIMARY,'robust','uniform','uniform_corrected','pooled','pooled_corrected','no_clock',
      'rank_all_names','unadjusted','four_block','episode','anchor_lr')
FORMAT='crossfit-stf-risk-v1'
PARENTS={FIRST:'20261230-phase2-osr-budget-wisig-s2026092701-r250',
         '20261230-phase2-osr-budget-wisig-s2026092701-r246':'20261230-phase2-osr-budget-wisig-s2026092701-r251'}


def quality(iq):
    """Normalized residual after projecting repeated cycles onto a common template."""
    wave=iq[:,0].astype(float)+1j*iq[:,1]
    z=wave[:,20:180].reshape(len(iq),8,20)
    step=np.angle(np.sum(z[:,1:]*z[:,:-1].conj(),axis=(1,2)))
    v=z*np.exp(-1j*step[:,None,None]*np.arange(8)[None,:,None])
    mse=np.sum(abs(v-v.mean(1,keepdims=True))**2,axis=(1,2))
    return mse/np.maximum(1.e-12,np.sum(abs(v)**2,axis=(1,2)))


def fields(f,iq):
    require(f.shape==(len(iq),six.DEPTH,320) and iq.shape==(len(f),2,256)
            and np.isfinite(f).all() and np.isfinite(iq).all(),'Wrong observation')
    a,e=measure(iq)
    return f,np.column_stack((a[:,0],e[:,0,0].clip(1.e-10)))


def similarity(q,s):
    f,clock=q
    reference,other=s
    scores=six.grams(f,reference)[0].transpose(1,2,0)
    branches=[]
    for indices in ((8,29),(10,31),(12,33),(13,14,15,34,35,36),(16,17,37,38)):
        def group(a):
            x=a[:,indices].astype(float).reshape(len(a),-1)
            return x/np.maximum(1.e-10,np.linalg.norm(x,axis=1,keepdims=True))
        branches.append(group(f)@group(reference).T)
    variance=clock[:,None,1]+other[None,:,1]
    residual=(clock[:,None,0]-other[None,:,0])**2
    overlap=np.sqrt(variance/(variance+residual))
    reliability=(2*np.sqrt(clock[:,None,1]*other[None,:,1])/variance)**.5
    return np.concatenate((scores,np.stack([*branches,overlap*reliability],axis=-1)),axis=2)


def objective(beta,X,groups,robust=True):
    """Smoothed maximum of within-quality pairwise ranking losses + balanced log loss."""
    total=len(X)//2
    z=X@beta[:-1]+beta[-1]
    p=z[:total]
    q=z[total:]
    losses=[]
    gradients=[]
    for ix in groups:
        gap=q[ix][None,:]-p[ix][:,None]
        losses.append(np.logaddexp(0.,gap).mean())
        v=expit(gap)/gap.size
        g=np.zeros_like(z)
        g[ix]=-v.sum(1)
        g[total+ix]=v.sum(0)
        gradients.append(g)
    losses=np.array(losses)
    if robust:
        w=softmax(8.*losses)
        rank=(logsumexp(8.*losses)-np.log(len(groups)))/8.
    else:
        w=np.full(len(losses),1./len(losses))
        rank=losses.mean()
    target=np.arange(len(z))<total
    balanced=(np.logaddexp(0,z)-target*z).mean()
    dz=.6*(w@np.stack(gradients))+.4*(expit(z)-target)/len(z)
    value=.6*rank+.4*balanced+.005*beta[:-1]@beta[:-1]
    return value,np.r_[X.T@dz+.01*beta[:-1],dz.sum()]


def contrast(x,noise,robust):
    mu=x.mean(0)
    sd=x.std(0).clip(1.e-6)
    data=np.clip((x-mu)/sd,-6.,6.)
    groups=np.array_split(np.argsort(noise,kind='stable'),3)
    opt=minimize(objective,np.zeros(x.shape[1]+1),args=(data,groups,robust),jac=True,
                 method='L-BFGS-B',options=dict(maxiter=300))
    require(opt.success and np.isfinite(opt.x).all(),'Support rank optimization failed')
    return np.stack((mu,sd,opt.x[:-1],np.full_like(mu,opt.x[-1])))


def learn(v,iq,n):
    g=similarity(v,v)
    pos,neg=zip(*episode.trials(g,n),strict=True)
    a=np.concatenate(pos)
    b=np.concatenate(neg)
    features=episode.fields(np.concatenate((a,b)))
    y=np.r_[np.ones(len(a)),np.zeros(len(b))]
    u=quality(iq)
    noise=np.concatenate([u[j::5] for j in range(5)])
    return (contrast(features[0],noise,True),contrast(features[0],noise,False),
            train(features[0],y),contrast(features[-1],noise,True)),np.quantile(noise,[1/3,2/3]).tolist()


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    evidence: tuple
    params: tuple

    def raw(self,f,iq):
        g=similarity(fields(f,iq),self.evidence).reshape(len(iq),len(self.names),20,-1)
        z=episode.fields(g)
        return np.column_stack([apply(z[0],w) for w in self.params[:3]]+[apply(z[-1],self.params[-1])])

    @staticmethod
    def scores(z,p,a,mu,prior,ref):
        require(z.shape==(len(p),4) and len(a)==len(p)==len(mu)==len(prior)==len(ref)
                and np.all((p>=0)&(p<mu.shape[1])) and np.all((a>=0)&(a<mu.shape[1])),
                'Incompatible enrollment states')
        idx=np.arange(len(p))
        named=mu[idx,p]
        corr=np.tanh(.5*z)
        out=np.column_stack((named+corr[:,0],z[:,0],z[:,1],named+corr[:,1],z[:,2],
           named+corr[:,2],named+corr[:,3],mu.max(1)+corr[:,0],named,prior,ref,mu[idx,a]+corr[:,0]))
        require(np.isfinite(out).all(),'Nonfinite rank correction')
        return out

    @classmethod
    def load(cls,path,names,ids,bank):
        with np.load(path,allow_pickle=False) as f:
            require(str(f['format'])==FORMAT and tuple(names)==tuple(f['names']) and
                    tuple(ids)==tuple(f['ids']) and len(ids)==len(bank[0])==20*len(names),
                    'Mismatched score state')
            return cls(tuple(names),tuple(ids),bank,tuple(f[f'w{i}'] for i in range(4)))

def registration(root,c,out,parent):
    names=[]
    all_ids=[]
    features=[]
    iq=[]
    states=[]
    for n,sid,batch,ids,y,x in support(root.parent,c):
        names.extend(batch)
        all_ids.extend(ids.tolist())
        iq.append(x)
        with np.load(parent/f'enrollment-{n}.npz',allow_pickle=False) as f:
            require(f['names'].tolist()==batch and np.array_equal(f['ids'],ids)
                    and np.array_equal(f['x'][:,-512:],x.reshape(len(ids),512)),
                    'Enrollment block is not from this capsule')
            features.append(f['f'])
        now=perf_counter()
        packets=np.concatenate(iq)
        bank=fields(np.concatenate(features),packets)
        params,cut=learn(bank,packets,n)
        path=out/f'osr-{n}.npz'
        with path.open('xb') as file:
            np.savez(file,format=FORMAT,names=names,ids=all_ids,
                     **{f'w{i}':w for i,w in enumerate(params)})
        model=Detector.load(path,names,all_ids,bank)
        row=dict(n=n,sid=sid,count=len(all_ids),detector_fit_and_reload_s=perf_counter()-now,
                 detector_bytes=path.stat().st_size,quality_tertiles=cut)
        states.append((model,row))
        print('FROZEN',row,flush=True)
    return states


def predict(out,parent,ids,f,iq,model,row):
    n=row['n']
    with np.load(parent/f'pred-{n}.npz',allow_pickle=False) as match:
        require(np.array_equal(ids,match['ids']) and tuple(match['names'])==model.names and
                tuple(match['support_ids'])==model.ids and str(match['sid'])==row['sid']
                and match['arms'][0]=='block_corrected','Record or naming mismatch')
        p,a=match['pred'],match['anchor']
        mean,old,ref=match['per_name'],match['scores'][:,0],match['episode_score']
    tick=perf_counter()
    one=model.raw(f[:1],iq[:1])
    row['B1_detector_s']=perf_counter()-tick
    tick=perf_counter()
    z=np.concatenate([model.raw(f[i:i+64],iq[i:i+64]) for i in range(0,len(ids),64)])
    require(np.allclose(one,z[:1],atol=1.e-6,rtol=1.e-6),'Cross-packet coupling')
    val=model.scores(z,p,a,mean,old,ref)
    row['detector_s']=perf_counter()-tick
    with (out/f'pred-{n}.npz').open('xb') as file:
        np.savez(file,ids=ids,names=model.names,arms=ARMS,pred=p,anchor=a,scores=val,
                 support_ids=model.ids,sid=row['sid'],correction=z)
    print('PREDICTED',n,row['detector_s'],flush=True)


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_robust' and c['replay']==panel(c) and
            c['block_run']==PARENTS[panel(c)],'Unmatched upstream')
    parent=root.parent/c['block_run']/'osr'
    meta=read(parent/'complete.json')
    require(meta['space']==POSITION and meta['primary']=='block_corrected'
            and meta['upstream']==panel(c) and meta['run']==c['block_run']
            and [r['sid'] for r in meta['stages']]==c['splits'],'Prior outputs incomplete')
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=registration(root,c,out,parent)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'ids','iq'},'Unexpected query fields')
        ids,iq=f['ids'],f['iq']
        require(len(set(ids))==len(ids)==len(iq) and not set(ids).intersection(states[-1][0].ids),
                'Unmatched or duplicate packets')
    with np.load(parent/'blind_observations.npz',allow_pickle=False) as f:
        require(np.array_equal(ids,f['ids']) and np.array_equal(f['x'][:,-512:],iq.reshape(len(ids),512)),
                'Feature coordinates changed')
        feature=f['f']
    for model,row in states:
        predict(out,parent,ids,feature,iq,model,row)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
              packets=len(ids),stages=[row for _,row in states],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
