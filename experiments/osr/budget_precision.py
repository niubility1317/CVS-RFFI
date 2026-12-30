"""Fit variance components from within-name differences in currently approved IQ measurements."""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_metric as metric,budget_temporal as timeline,budget_quotient as field
from . import budget_committee as ensemble,budget_oob as oob,budget_shrink as risk
from .budget_risk import cpu_smoke
from .budget_information import load_inputs
from .budget_interface import check,POSITION,panel,published,support,original,FIRST

VERSION='within-moment-precision-v1'
PRIMARY='precision_update'
ARMS=(PRIMARY,'unshrunk','observation_only','enrollment_only','both','full_against_base',
      'local_only','prior','field','anchor_lr')
GEOMETRY={True:'20261230-phase2-osr-budget-wisig-s2026092701-r292',
          False:'20261230-phase2-osr-budget-wisig-s2026092701-r293'}


def nnls2(a,b):
    """Two non-negative variance components, including both axes and the origin."""
    axes=np.diag(np.maximum(0.,np.divide(b,np.diag(a),out=np.zeros(2),where=np.diag(a)>0)))
    candidates=[np.zeros(2),*axes]
    both=np.linalg.pinv(a,hermitian=True)@b
    if (both>=0).all():
        candidates.append(both)
    return min(candidates,key=lambda x:x@a@x-2*b@x)


def fit_components(residual,terms,k):
    # For r_i=x_i - mean(x), subtracting the within-class average of r_i r_i^T
    # cancels the common covariance and leaves (1-2/k) times the local variation.
    require(k>2 and len(residual)%k==0 and len(terms)==2,'Invalid moment groups')
    def center(v):
        s=v.reshape(-1,k,*v.shape[1:])
        return (s-s.mean(1,keepdims=True)).ravel()
    target=center(residual[:,:,None]*residual[:,None,:])
    x=[(1.-2./k)*center(t) for t in terms]
    a=np.array([[left@right for right in x] for left in x])
    b=np.array([v@target for v in x])
    return nnls2(a,b)


def logpdf(difference,cov):
    # Common terms cancel between enrolled and unknown identities.
    t=np.linalg.cholesky(cov)
    y=np.linalg.solve(t,difference[...,None])[...,0]
    return -.5*np.sum(y*y,axis=-1)-np.log(t.diagonal(axis1=-1,axis2=-2)).sum(-1)


def covariance(matrices,transform,scale):
    return transform@matrices.astype(float)@transform.T*scale


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    transform: np.ndarray
    scales: np.ndarray
    weights: np.ndarray
    floor: np.ndarray
    prior: np.ndarray
    equal_mean: np.ndarray
    equal_cov: np.ndarray
    weighted_mean: np.ndarray
    weighted_cov: np.ndarray

    @classmethod
    def fit(cls,data,k=15):
        z=data[0].astype(float)
        d=z.shape[1]
        require(len(z)%k==0 and len(z)//k>=2,'Inconsistent class counts')
        n=len(z)//k
        centers=z.reshape(n,k,d).mean(1)
        mean=centers.mean(0)
        err=z-centers.repeat(k,axis=0)
        w=metric.shrink_cov(err,n*(k-1))
        inv=np.linalg.inv(np.linalg.cholesky(w))
        centered=(z-mean)@inv.T
        residual=err@inv.T
        prior=metric.psd(inv@metric.psd(metric.shrink_cov(centers-mean,n-1)-w/k)@inv.T)
        scales=[]
        components=[]
        for raw in data[1:]:
            values=covariance(raw,inv,1.)
            scale=d/max(np.trace(values.mean(0)),1.e-12)
            scales.append(scale)
            components.append(values*scale)
        beta=fit_components(residual,components,k)
        extra=beta[0]*components[0]+beta[1]*components[1]
        # Match the remaining mean pooled error on its PSD subspace.
        eye=np.eye(d)
        floor=metric.psd(eye-extra.mean(0))+1.e-5*eye
        precision=np.linalg.inv(floor+extra)
        total=precision.reshape(n,k,d,d).sum(1)
        info=(precision@centered[:,:,None]).reshape(n,k,d).sum(1)
        post=np.linalg.solve(eye+prior@total,np.broadcast_to(prior,(n,d,d)))
        post=.5*(post+post.transpose(0,2,1))
        location=(post@info[:,:,None])[:,:,0]
        pooled=np.linalg.solve(eye+k*prior,prior)
        pooled=.5*(pooled+pooled.T)
        average=(centers-mean)@inv.T@(k*pooled)
        return cls(mean,inv,np.array(scales),beta,floor,prior,average,pooled,location,post)

    def predict(self,data):
        z=(data[0].astype(float)-self.mean)@self.transform.T
        live=self.floor+sum(covariance(raw,self.transform,v*w) for raw,v,w in
                            zip(data[1:],self.scales,self.weights,strict=True))
        pooled=np.eye(z.shape[1])
        results=[]
        for measurement in (pooled,live):
            null=logpdf(z,self.prior+measurement)[:,None]
            for center,uncert in ((self.equal_mean,self.equal_cov),(self.weighted_mean,self.weighted_cov)):
                cov=(measurement[:,None] if measurement.ndim==3 else measurement)+uncert
                results.append(logpdf(z[:,None,:]-center,cov)-null)
        # Fixed, measurement-only, enrollment-only, joint.
        ans=np.stack([results[k] for k in (0,2,1,3)],axis=2)
        require(np.isfinite(ans).all(),'Unstable precision likelihoods')
        return ans

    def save(self,path,state,sid):
        with path.open('xb') as f:
            np.savez(f,ids=state.ids,names=state.names,sid=sid,version=VERSION,**vars(self))

    @classmethod
    def load(cls,path,state,sid):
        with np.load(path,allow_pickle=False) as f:
            require(tuple(f['names'])==state.names and tuple(f['ids'])==state.ids and
                    str(f['sid'])==sid and str(f['version'])==VERSION,'Wrong predictive covariance')
            return cls(**{k:f[k] for k in cls.__annotations__})


def action(alpha,values,old,anchor,base):
    ref,full,pooled,obs,reg,joint=values.T
    step=2.*alpha*(full-pooled)
    results=np.column_stack((old+step,old+2.*(full-pooled),old+2.*(obs-pooled),
             old+2.*(reg-pooled),old+2.*(joint-pooled),old+2.*(full-ref),2.*full-1.,old,base,anchor+step))
    require(results.shape==(len(old),len(ARMS)) and np.isfinite(results).all(),'Invalid precision gain')
    return results


def prepare(c,root,states,out,cal,geometry):
    signals=[]
    physical=[]
    result=[]
    before=0
    for (state,row),(n,sid,_,ids,_,x) in zip(states,support(root.parent,c),strict=True):
        t=perf_counter()
        with np.load(geometry/f'geometry-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and str(f['sid'])==sid and str(f['version'])==metric.VERSION,
                    'Mismatched input derivatives')
            signals.append(tuple(f[k] for k in ('z','noise','channel')))
        physical.append(field.measure(x))
        data=tuple(np.concatenate(v) for v in zip(*signals,strict=True))
        phy=tuple(np.concatenate(v) for v in zip(*physical,strict=True))
        raw,_=oob.merge(cal,n,sid,state.ids,before)
        bank,coef,alpha,stats=metric.learn(data,phy,raw,model_class=Model,calibration_ref=2)
        reload=[]
        for i,m in enumerate(bank):
            path=out/f'posterior-{i}-{n}.npz'
            m.save(path,state,sid)
            reload.append(Model.load(path,state,sid))
            row['detector_bytes']+=path.stat().st_size
        path=out/f'mix-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,alpha=alpha,
                     **{f'w{i}':w for i,w in enumerate(coef)})
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids and
                    tuple(f['names'])==state.names,'Registration changed')
            result.append((reload,tuple(f[f'w{i}'] for i in range(6)),float(f['alpha']),phy))
        row['detector_bytes']+=path.stat().st_size
        row.update(fit_s=perf_counter()-t,coefficients=[v.weights.tolist() for v in bank],**stats)
        print('PRECISION_FROZEN',n,row['fit_s'],row['coefficients'],flush=True)
        before=n
    return result

def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['cpu_only'] and c['verifier']=='budget_precision'
            and c['geometry_run']==GEOMETRY[panel(c)==FIRST] and c['policy_run']==ensemble.POLICY[panel(c)==FIRST],
            'Wrong precision inputs')
    d,paths=timeline.frozen(root,c)
    cal,detector=load_inputs(root,c)
    prior=root.parent/c['policy_run']/'osr'
    geometry=root.parent/c['geometry_run']/'osr'
    for folder,method,base in ((prior,risk.PRIMARY,detector.parent.name),(geometry,metric.PRIMARY,c['policy_run'])):
        meta=read(folder/'complete.json')
        require(meta['run']==folder.parent.name and meta['upstream']==panel(c) and meta['primary']==method
                and meta['base']==base and meta['space']==POSITION,'Mismatched input role')
    cpu_smoke(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=prepare(c,root,states,out,cal,geometry)
    print('ALL_PRECISION_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet metadata')
        keys,x=f['ids'],f['iq']
    v=field.measure(x)
    with np.load(geometry/'blind_geometry.npz',allow_pickle=False) as f:
        require(np.array_equal(f['ids'],keys) and str(f['version'])==metric.VERSION,'Incorrect geometry order')
        q=tuple(f[k] for k in ('z','noise','channel'))
    for info,(bank,weights,alpha,phys) in zip(timeline.inputs(root,c,states,d,paths),models,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,ids) and np.array_equal(ids,f['ids']) and tuple(f['names'])==state.names
                    and tuple(f['support_ids'])==state.ids and str(f['sid'])==row['sid']
                    and np.array_equal(f['pred'],p) and np.array_equal(f['anchor'],a)
                    and tuple(f['arms'])==risk.ARMS,'Changed name, observation or decision')
            old,anchor,base=(f['scores'][:,risk.ARMS.index(k)] for k in (risk.PRIMARY,'anchor_lr','field'))
        def estimate(ix):
            return metric.estimate(bank,weights,metric.part(q,ix),metric.part(v,ix),phys,table[ix])
        t=perf_counter()
        first=estimate(slice(0,1))
        mid=perf_counter()
        values=np.concatenate([estimate(slice(j,j+24)) for j in range(0,len(x),24)])
        require(np.allclose(first,values[:1],atol=1.e-5,rtol=1.e-5),'Inter-packet dependence')
        scores=action(alpha,values,old,anchor,base)
        row.update(B1_detector_s=mid-t,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=state.names,ids=ids,support_ids=state.ids,sid=row['sid'],arms=ARMS,
                     pred=p,anchor=a,scores=scores,estimates=values)
        print('PRECISION_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(keys),
          stages=[r for _,r in states],upstream=panel(c),base=c['policy_run'],geometry=c['geometry_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
