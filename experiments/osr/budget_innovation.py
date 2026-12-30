"""Project the unknown packet channel out of a shared transmitter perturbation.

For each received observation the complex channel is a nuisance parameter.
One Gauss-Newton step learns a common short, transition and long residual across
the registered shots of a device. No training source or test-statistic input.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as timeline,budget_quotient as field,budget_oob as oob
from .budget_risk import cpu_smoke
from .budget_simplex import interval,BLOCKS
from .budget_information import load_inputs
from .budget_density import train,apply
from .budget_episode import omit
from .budget_interface import check,POSITION,panel,published,support,original
from .tangent import ideal

VERSION='profiled-waveform-innovation-v1'
PRIMARY='profiled_innovation'
ARMS=(PRIMARY,'protected','full_template','steady','switch','long','local_logit','field','anchor_lr')
TIMES=np.arange(5,251)
LAGS=np.arange(-5,6)
AT=TIMES[:,None]-LAGS
DESIGN=np.where(AT<200,ideal(AT,False),ideal(AT,True))
Q=np.linalg.qr(DESIGN,mode='reduced')[0]


def basis():
    # 20 repeated degrees of freedom, 51 independent transient coordinates and 45 long.
    edges=np.r_[:20,180:206,251:256]
    d=np.zeros((256,20+len(edges)+45))
    d[20:180,:20]=np.tile(np.eye(20),(8,1))/np.sqrt(8.)
    d[edges,20:71]=np.eye(len(edges))
    d[206:251,71:]=np.eye(45)
    return d


D=basis()
PIECES=np.stack((np.ones(116,bool),np.arange(116)<20,
           (np.arange(116)>=20)&(np.arange(116)<71),np.arange(116)>=71))


@lru_cache(maxsize=1)
def projected_operators():
    j=D[AT].transpose(1,0,2)
    # B_l = (I - Q Q*) D_l. The QR projection removes all first-order tap changes.
    b=j-Q@(Q.conj().T@j)
    z=b.transpose(1,0,2).reshape(len(TIMES),-1)
    fisher=(z.conj().T@z).reshape(len(LAGS),116,len(LAGS),116).transpose(0,2,1,3)
    return b,np.ascontiguousarray(fisher.reshape(len(LAGS)**2,-1))


def observe(iq,physical):
    require(iq.shape==(len(physical[-1]),2,256) and np.isfinite(iq).all(),'Wrong received window')
    freq=physical[-1][:,0]
    noise=physical[-1][:,3]
    x=iq[:,0].astype(float)+1j*iq[:,1]
    scale=np.sqrt((abs(x[:,20:180])**2).mean(1))
    require((scale>1.e-9).all() and np.isfinite(freq).all(),'Unobservable packet')
    y=x[:,TIMES]*np.exp(-1j*freq[:,None]*TIMES/20.)/scale[:,None]
    taps=field.solve(DESIGN,y,noise)
    residual=y-(y@Q.conj())@Q.T
    # Apply the adjoint shift at every active lag, avoiding a per-packet 256x256 matrix.
    grad=np.zeros_like(x)
    for j,lag in enumerate(LAGS):
        grad[:,5-lag:251-lag]+=taps[:,j,None].conj()*residual
    g=grad@D
    h=(taps[:,:,None].conj()*taps[:,None,:]).reshape(len(x),-1)
    return g,h,noise


def templates(observation,n):
    g,h,error=observation
    require(len(g)==len(h)==len(error)==n*15,'Wrong reference block size')
    g=g.reshape(n,15,-1)
    h=h.reshape(n,15,-1)
    e=error.reshape(n,15)
    # The median per transmitter is local to its current 15 records.
    w=1./(e+np.median(e,axis=1,keepdims=True)+1.e-7)
    w/=w.sum(1,keepdims=True)
    hbar=(h*w[:,:,None]).sum(1)
    linear=(g*w[:,:,None]).sum(1)
    b,operator=projected_operators()
    fisher=(hbar@operator).reshape(n,116,116)
    ridge=np.trace(fisher,axis1=1,axis2=2).real/116.
    cov=fisher+(ridge[:,None,None]+1.e-7)*np.eye(116)
    delta=np.linalg.solve(cov,linear[:,:,None])[:,:,0]
    # First-order class model, one and the same estimate for all field ablations.
    signals=(delta[:,None,:]*PIECES).reshape(-1,116)
    response=(b.reshape(-1,116)@signals.T).T.reshape(-1,len(LAGS),len(TIMES))
    penalty=response.conj()@response.transpose(0,2,1)
    return signals,penalty.reshape(len(signals),-1)


def improvements(observation,templates):
    g,h,error=observation
    signals,penalty=templates
    # Profile residual energy at zero minus its value under the registered perturbation.
    delta=(2.*(g@signals.conj().T)-(h@penalty.T)).real
    return delta.reshape(len(g),-1,len(PIECES))/(error[:,None,None]+1.e-6)


def design(scores,reference,improvements):
    t=timeline.lower(scores)
    base=field.features(t,reference.mean(2))[1]
    def norm(x):
        return (x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1.e-8)
    z=norm(t)
    g=norm(improvements)
    i=np.arange(len(z))
    best=z.argmax(1)
    joint=logsumexp(z[:,:,None]+g,axis=1)-logsumexp(z,axis=1)[:,None]-logsumexp(g,axis=1)+np.log(z.shape[1])
    gain=improvements[i,best]
    features=np.stack((joint,g[i,best],g.max(1),(z[:,:,None]*g).mean(1),
                       np.arcsinh(gain)),axis=2)
    extra=features.reshape(len(z),-1)
    return (base,np.column_stack((base,extra)),*(np.column_stack((base,s)) for s in features.transpose(1,0,2)))


def part(x,ix):
    return tuple(v[ix] for v in x)


def learn(physical,obs,raw):
    n=raw.shape[1]
    require(raw.shape==(n*20,n,3,2) and len(obs[0])==n*20,'Unmatched control probes')
    refs=[]
    signal=field.similarity(physical,physical)
    features=[]
    labels=[]
    for b in range(4):
        held=np.tile(BLOCKS==b,n)
        y=np.flatnonzero(held)//20
        model=templates(part(obs,~held),n)
        refs.append(model)
        delta=improvements(part(obs,held),model)
        g=signal[held][:,~held].reshape(-1,n,15,6)
        a=raw[held].sum(3)
        other=(y+1+np.arange(len(y))%(n-1))%n
        for k,removed in enumerate((other,y)):
            features.append(design(omit(a,removed),omit(g,removed),omit(delta,removed)))
            labels.append(np.full(len(y),k==0))
    fits=tuple(train(np.concatenate(q),np.concatenate(labels)) for q in zip(*features,strict=True))
    return tuple(np.stack(p) for p in zip(*refs,strict=True)),fits

@dataclass(frozen=True)
class Profile:
    bank: tuple
    fits: tuple
    physical: tuple

    @classmethod
    def load(cls,path,state,sid,physical):
        with np.load(path,allow_pickle=False) as f:
            require(tuple(f['ids'])==state.ids and tuple(f['names'])==state.names and
                    str(f['version'])==VERSION and str(f['sid'])==sid,'Wrong profile calibration')
            return cls((f['signals'],f['penalties']),tuple(f[f'w{k}'] for k in range(6)),physical)

    def logits(self,q,obs,table):
        n=table.shape[1]
        g=field.similarity(q,self.physical).reshape(len(table),n,20,6)
        output=[]
        scores=table.sum(3)
        for b in range(4):
            response=improvements(obs,tuple(v[b] for v in self.bank))
            z=design(np.delete(scores,b,axis=2),g[:,:,BLOCKS!=b],response)
            output.append(np.column_stack([apply(x,w) for x,w in zip(z,self.fits,strict=True)]))
        values=np.stack(output,axis=1)
        return values


def decisions(values,old):
    change=values[:,:,1:]-values[:,:,:1]
    gain=change.mean(1)
    # Additional evidence is a fitted logit difference relative to the same calibration
    # without the waveform. The whole four-block interval is a separate ablation.
    s=old[:,None]+np.tanh(.5*gain)
    safe=old+np.tanh(.5*interval(change[:,:,0]))
    final=np.column_stack((s[:,0],safe,s[:,1:],values[:,:,1].mean(1),old,s[:,0]))
    require(final.shape==(len(old),len(ARMS)) and np.isfinite(final).all(),'Broken decision output')
    return final


def calibrate(c,root,cal,out,states):
    wave=[]
    models=[]
    old=0
    for (n,sid,_,_,_,x),(state,row) in zip(support(root.parent,c),states,strict=True):
        tick=perf_counter()
        wave.append(x)
        iq=np.concatenate(wave)
        phys=field.measure(iq)
        data=observe(iq,phys)
        raw,_=oob.merge(cal,n,sid,state.ids,old)
        bank,coeff=learn(phys,data,raw)
        file=out/f'profile-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,signals=bank[0],penalties=bank[1],
                     **{f'w{i}':w for i,w in enumerate(coeff)})
        models.append(Profile.load(file,state,sid,phys))
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-tick,template_coordinates=116)
        print('PROFILE_FROZEN',n,row['fit_s'],flush=True)
        old=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_innovation' and c['cpu_only'],'Wrong profile method')
    d,paths=timeline.frozen(root,c)
    cal,prior=load_inputs(root,c)
    cpu_smoke(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=calibrate(c,root,cal,out,states)
    print('ALL_PROFILES_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet information')
        keys,x=f['ids'],f['iq']
    tick=perf_counter()
    v=field.measure(x)
    observed=observe(x,v)
    preparation_s=perf_counter()-tick
    for info,model in zip(timeline.inputs(root,c,states,d,paths),models,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,ids) and np.array_equal(ids,f['ids']) and tuple(f['names'])==state.names
                    and tuple(f['support_ids'])==state.ids and str(f['sid'])==row['sid']
                    and np.array_equal(f['pred'],p) and np.array_equal(f['anchor'],a)
                    and f['arms'][0]==field.PRIMARY,'Mismatched nomination or field control')
            old=f['scores'][:,0]
        t=perf_counter()
        q=field.measure(x[:1])
        one=decisions(model.logits(q,observe(x[:1],q),table[:1]),old[:1])
        mid=perf_counter()
        output=[]
        for j in range(0,len(x),96):
            ix=slice(j,j+96)
            output.append(model.logits(part(v,ix),part(observed,ix),table[ix]))
        logits=np.concatenate(output)
        scores=decisions(logits,old)
        require(np.allclose(one,scores[:1],rtol=1.e-5,atol=1.e-6),'Cross-packet coupling')
        row.update(B1_detector_s=mid-t,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,sid=row['sid'],support_ids=state.ids,
                     pred=p,anchor=a,scores=scores,arms=ARMS,logits=logits)
        print('PROFILE_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in states],upstream=panel(c),base=c['detector_run'],
          preparation_s=preparation_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
