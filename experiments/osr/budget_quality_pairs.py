"""Compare transmitters at matched measurement quality using paired registration-only distributions."""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
from scipy.special import expit,logsumexp
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_hit as hit,budget_replay as replay,budget_temporal as timeline
from . import budget_episode as episode,budget_nomination as nom,budget_metric as metric
from . import budget_committee as models,budget_shrink as risk,budget_transfer_set as network
from . import budget_influence_set as previous
from .budget_interface import check,panel,POSITION,published,support,FIRST
from .budget_density import apply


PRIMARY='matched_quality'
ARMS=(PRIMARY,'unshrunk','no_quality','direct_model','member_shift','risk_anchor_gain',
      'prior','risk','signature','field','anchor_lr')
VERSION='quality-paired-residual-v1'


def coordinates(x,y):
    # A symmetric basis in observed log residuals. Both arguments are measured,
    # never truth-side scene categories. No standalone quality threshold.
    left,right=np.broadcast_arrays(x,y)
    return np.stack((np.ones_like(left),left+right,left*right,(left-right)**2),axis=-1)


def halves(quality):
    n=len(quality)//20
    a=quality.reshape(n,2,10)
    return np.stack([a[:,1],a[:,0]])[np.arange(len(quality))%20//10]


def normalized_pair_values(x):
    return np.log(np.maximum(x,1.e-8))


def linear_fit(basis,values):
    # An unpenalized intercept, the remaining slopes have one average observation
    # of shrinkage per basis coefficient.
    g=basis.T@basis
    penalty=np.diag(np.diag(g)/len(basis))
    penalty[0,0]=0.
    return np.linalg.solve(g+penalty+np.diag([0.,1.e-6,1.e-6,1.e-6]),basis.T@values)


@dataclass(frozen=True)
class Contrast:
    location: np.ndarray
    scale: np.ndarray
    qref: np.ndarray
    mid: np.ndarray
    offset: np.ndarray
    slope: np.ndarray
    direction: np.ndarray

    @classmethod
    def fit(cls,x,quality):
        n=x.shape[1]
        require(x.shape==(n*20,n,10,20) and len(quality)==len(x) and n>=3,'Wrong enrollment comparison')
        r=normalized_pair_values(quality)
        mu=float(r.mean())
        sd=max(float(r.std()),1.e-5)
        u=np.clip((r-mu)/sd,-4.,4.)
        d=coordinates(u[:,None,None],halves(u)).reshape(-1,4)
        v=x.reshape(-1,20).astype(float)
        genuine=np.broadcast_to(np.arange(n)[None,:,None]==(np.arange(len(x))//20)[:,None,None],
                                  x.shape[:3]).ravel()
        # Equal weight for the same and different transmitter populations.
        loc=.5*(v[genuine].mean(0)+v[~genuine].mean(0))
        scale=np.sqrt(.5*((v[genuine]-loc)**2).mean(0)+.5*((v[~genuine]-loc)**2).mean(0)).clip(1.e-6)
        z=np.clip((v-loc)/scale,-6.,6.)
        fixed=[]
        fitted=[]
        residual=[]
        for selected in (genuine,~genuine):
            fixed.append(z[selected].mean(0))
            fit=linear_fit(d[selected],z[selected])
            fitted.append(fit)
            e=z[selected]-d[selected]@fit
            residual.append(metric.shrink_cov(e,len(e)-1))
        w=np.linalg.inv(.5*(residual[0]+residual[1]))
        return cls(loc,scale,np.array([mu,sd]),.5*(fixed[0]+fixed[1]),w@(fixed[0]-fixed[1]),
                   .5*(fitted[0]+fitted[1]),(fitted[0]-fitted[1])@w)

    def compare(self,x,left,right):
        z=np.clip((x-self.location)/self.scale,-6.,6.)
        def normalize(a):
            return np.clip((normalized_pair_values(a)-self.qref[0])/self.qref[1],-4.,4.)
        d=coordinates(normalize(left)[:,None,None],normalize(right))
        fixed=(z-self.mid)@self.offset
        matched=((z-d@self.slope)*(d@self.direction)).sum(3)
        return np.stack((fixed,matched),axis=3)


def describe(x,logits,links,proposal=None):
    _,base,p=network.design(x,logits,proposal)
    idx=np.arange(len(p))
    def summarize(f):
        avg=f.mean(2)
        near=np.partition(f,-3,axis=2)[:,:,-3:].mean(2)
        t=.5*(avg+near)
        z=(t-t.mean(1,keepdims=True))/np.sqrt(t.var(1,keepdims=True)+1.e-7)
        agreement=logsumexp(logits+z,axis=1)-logsumexp(logits,axis=1)-logsumexp(z,axis=1)+np.log(t.shape[1])
        return np.column_stack((avg[idx,p],near[idx,p],z[idx,p],z.max(1),t.max(1),agreement,
                                (z.argmax(1)==p).astype(float),f[idx,p].std(1)))
    fixed=summarize(links[:,:,:,0])
    matched=summarize(links[:,:,:,1])
    return (base,np.column_stack((base,fixed)),np.column_stack((base,fixed,matched))),p


def calibrate(data,pairs,noise,nets):
    n=pairs.shape[1]
    y=np.arange(len(pairs))//20
    links=np.empty((*pairs.shape[:3],2))
    params=[]
    for k in range(3):
        test=y%3==k
        sub,_,_=network.training_subset(pairs,noise,k)
        model=Contrast.fit(sub,noise[~test])
        links[test]=model.compare(pairs[test],noise[test],halves(noise)[test])
        params.append(model)
    samples=[]
    targets=[]
    other=(y+1+np.arange(len(y))%(n-1))%n
    for j,drop in enumerate((other,y)):
        logits=np.empty((len(y),n-1))
        for k,net in enumerate(nets):
            test=y%3==k
            logits[test]=net.logits(episode.omit(pairs[test],drop[test]))
        x,p=describe(episode.omit(data,drop),logits,episode.omit(links,drop))
        samples.append(x)
        targets.append((p==y-(other<y)) if j==0 else np.zeros(len(y),bool))
    x=tuple(np.concatenate(z) for z in zip(*samples,strict=True))
    target=np.concatenate(targets).astype(float)
    member=np.repeat([1.,0.],len(y))
    fits=[hit.fit(v,t) for t in (target,member) for v in x]
    estimates=np.empty((len(target),2))
    for j in range(n):
        test=np.tile(y==j,2)
        for k,v in enumerate(x[1:]):
            weights=hit.fit(v[~test],target[~test])
            estimates[test,k]=expit(apply(v[test],weights))
    residual=target-estimates[:,0]
    change=estimates[:,1]-estimates[:,0]
    # Both halves of the enrollment noise range share one coefficient.
    idx=np.tile(noise>np.median(noise),2)
    def means(v):
        return np.array([v[~idx].mean(),v[idx].mean()])
    require(idx.any() and not idx.all(),'No variation in registration noise')
    alpha=risk.worst_risk(means(change*change),means(change*residual))
    return params,fits,alpha,dict(alpha=alpha,brier_fixed=means(residual**2).tolist(),
              brier_matched=means((residual-change)**2).tolist(),
              brier_live=means((residual-alpha*change)**2).tolist())

def register(c,root,out,states,controls,api,trained,device):
    source,_,_,cal,_,sig,held=controls
    references=[]
    last=0
    activations=[]
    wave=[]
    for (stage,row),(n,sid,_,ids,_,x) in zip(states,support(root.parent,c),strict=True):
        t=perf_counter()
        with np.load(source/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and tuple(f['names'])==stage.names and np.array_equal(f['ids'],ids)
                    and np.array_equal(f['a_observed_iq'],x),'Unmatched support')
            a,b=({k[2:]:f[k] for k in f if k.startswith(pre)} for pre in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        activations.append(api.protected.views(a,b))
        wave.append(x)
        v=tuple(np.concatenate(z) for z in zip(*activations,strict=True))
        terms,phys,grad=hit.trials((cal,sig,held),stage,row,np.concatenate(wave),last)
        pair=network.comparison(v,phys,grad,v,phys,grad)
        nets=previous.load_networks(trained,n,sid,stage,device)
        metrics,weights,alpha,info=calibrate(terms,network.split_pairs(pair,n),phys[-1][:,3],nets)
        path=out/f'quality-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,version=VERSION,names=stage.names,ids=stage.ids,alpha=alpha,sid=sid,
                     **{f'contrast{i}_{k}':v for i,model in enumerate(metrics) for k,v in vars(model).items()},
                     **{f'w{i}':w for i,w in enumerate(weights)})
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['names'])==stage.names
                    and tuple(f['ids'])==stage.ids,'Mismatched readout')
            loaded=[Contrast(**{k:f[f'contrast{i}_{k}'] for k in Contrast.__annotations__}) for i in range(3)]
            references.append((v,phys,grad,nets,loaded,[f[f'w{j}'] for j in range(6)],float(f['alpha'])))
        row['detector_bytes']+=path.stat().st_size
        row.update(fit_s=perf_counter()-t,**info)
        last=n
        print('QUALITY_FROZEN',n,info,flush=True)
    return references


def decisions(ref,signal,physical,gradient,table,closed,p,a,risk_prior,risk_anchor,
              baseline,signature,prior,anchor):
    v,phys,grad,nets,comparators,weights,alpha=ref
    m,n=table.shape[:2]
    pairs=network.comparison(signal,physical,gradient,v,phys,grad).reshape(m,n,20,20)
    results=[]
    alternative=[]
    for b in range(2):
        q=pairs[:,:,b*10:b*10+10]
        raw=table[:,:,2*b:2*b+2]
        right=phys[-1][:,3].reshape(n,20)[:,b*10:b*10+10]
        data=nom.observed(closed,raw,q[:,:,:,10:16],q[:,:,:,16:])
        other=data[:,:,[1,0,*range(2,data.shape[2])]]
        for net,metric in zip(nets,comparators,strict=True):
            z=net.logits(q)
            links=metric.compare(q,physical[-1][:,3],right)
            x,_=describe(data,z,links,p)
            alt,_=describe(other,z,links,a)
            results.append(np.column_stack([expit(apply(v,w)) for v,w in zip((*x,*x),weights,strict=True)]))
            alternative.append(expit(apply(alt[2],weights[2]))-expit(apply(alt[1],weights[1])))
    raw,plain,matched,_,k0,k1=np.mean(results,axis=0).T
    diff=2.*(matched-plain)
    scores=np.column_stack((prior+alpha*diff,prior+diff,prior+2.*(plain-raw),prior+2.*(matched-raw),
             prior+2.*(k1-k0),risk_prior+alpha*diff,prior,risk_prior,signature,baseline,
             anchor+2.*alpha*np.mean(alternative,axis=0)))
    require(scores.shape==(m,len(ARMS)) and np.isfinite(scores).all(),'Invalid quality update')
    return scores


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_quality_pairs'
            and c['network_run']==previous.FROZEN[panel(c)==FIRST]
            and c['policy_run']==models.POLICY[panel(c)==FIRST],'Wrong source experiment')
    controls=hit.sources(root,c)
    trained=root.parent/c['network_run']/'osr'
    for folder,key,base in ((trained,network.PRIMARY,c['policy_run']),
                            (root.parent/c['policy_run']/'osr',risk.PRIMARY,c['detector_run'])):
        meta=read(folder/'complete.json')
        require(meta['primary']==key and meta['upstream']==panel(c) and meta['space']==POSITION
                and meta['base']==base,'Incompatible nomination source')
    api=published(rt['project'],c,'scalr_pooled_run')
    replay.device(c,rt,api)
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,controls[2])
    refs=register(c,root,out,states,controls,api,trained,'cuda:0')
    print('ALL_QUALITY_MODELS_FROZEN',flush=True)
    network.audit(root,c,api,states,controls,refs,out,decisions,ARMS,PRIMARY,network_control=trained)


if __name__=='__main__':
    run(*sys.argv[1:])
