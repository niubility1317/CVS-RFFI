"""Heteroscedastic, support-only identity likelihoods in frozen encoder coordinates.

The local covariance is propagated from one packet, with no perturbed
measurements or network training. The encoder and the classifier are fixed.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
from scipy.special import expit,logsumexp
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as timeline,budget_quotient as field,budget_oob as oob
from . import budget_replay as replay,budget_committee as ensemble
from .budget_differential import rotations
from .budget_information import load_inputs
from .budget_simplex import BLOCKS
from .budget_density import train,apply
from .budget_episode import omit
from .budget_interface import check,POSITION,panel,published,support,original,FIRST

DIM=96
SEED=2026123027
VERSION='packet-uncertainty-v1'
PRIMARY='posterior_gain'
ARMS=(PRIMARY,'uncapped','pooled','noise','channel','joint','relative_to_pooled','local_only',
      'prior','field','anchor_lr')


def moments(iq,z,gradient,noise):
    require(gradient.shape==(len(iq),z.shape[1],2,256) and iq.shape==(len(z),2,256),
            'Incorrect tangent shape')
    # For the complex link, measured E|noise|^2 is shared between two real coordinates.
    p=(iq[:,:,20:180].astype(float)**2).sum(1).mean(1)
    g=gradient.astype(float).reshape(len(iq),z.shape[1],512)
    sigma=(g@g.transpose(0,2,1))*(p*noise/2.)[:,None,None]
    # Linear derivative with respect to a complex FIR. No simulated signal is generated.
    q=iq[:,0].astype(float)+1j*iq[:,1]
    adj=gradient[:,:,0].astype(float)-1j*gradient[:,:,1]
    dots=[]
    for lag in range(-3,4):
        left=max(0,lag)
        right=min(256,256+lag)
        v=(adj[:,:,left:right]*q[:,None,left-lag:right-lag]).sum(2)
        dots.extend((v.real,-v.imag))
    response=np.stack(dots,axis=2)
    channel=response@response.transpose(0,2,1)
    require(all(np.isfinite(v).all() for v in (z,sigma,channel)),'Invalid observed covariance')
    return z.astype('f'),sigma.astype('f'),channel.astype('f')


def directions(seed=SEED):
    rng=np.random.default_rng(seed)
    return np.stack([np.linalg.qr(rng.normal(size=(160,DIM//4)),mode='reduced')[0].T for _ in range(4)])


def read_batch(reader,x,probes,device):
    import torch
    from torch.nn.functional import normalize
    with torch.enable_grad():
        iq=to_tensor(x,device,np.float32).requires_grad_(True)
        values=[]
        with reader.core.id_backbone.register_forward_hook(lambda m,args,y:values.append(y)):
            fusion=reader.features(rotations(iq).reshape(-1,2,256))
        require(len(values)==1,'Unexpected phase calls')
        parts=[fusion]+[values[0][k] for k in ('t_emb','f_emb','pa_local')]
        pooled=torch.stack([normalize(v,dim=1).reshape(8,len(iq),160).mean(0) for v in parts])
        z=torch.einsum('cbd,crd->crb',pooled,probes).reshape(DIM,len(iq))
        deriv=[torch.autograd.grad(z[j].sum(),iq,retain_graph=j+1<DIM)[0] for j in range(DIM)]
    return to_numpy(z.T.contiguous(),np.float32),to_numpy(torch.stack(deriv,1),np.float32)


class Reader:
    def __init__(self,c,reader,device='cuda:0'):
        require((c['metric_seed'],c['metric_dim'],c['microbatch'])==(SEED,DIM,4)
                and not reader.training and not any(p.requires_grad for p in reader.parameters()),
                'Changed estimator or non-frozen model')
        self.reader=reader
        self.device=device
        self.probes=to_tensor(directions(),device,np.float32)

    def read(self,x,noise):
        require(x.shape==(len(noise),2,256) and np.isfinite(x).all(),'Unmatched measured noise')
        rows=[]
        for j in range(0,len(x),4):
            sub=x[j:j+4]
            k=len(sub)
            data=sub if k==4 else np.concatenate((sub,np.repeat(sub[-1:],4-k,axis=0)))
            z,g=read_batch(self.reader,data,self.probes,self.device)
            rows.append(moments(sub,z[:k],g[:k],noise[j:j+k]))
            if j and j%384==0:
                print('OBSERVATIONS',j,len(x),flush=True)
        require(not any(p.grad is not None for p in self.reader.parameters()),'Non-frozen model')
        return tuple(np.concatenate(v) for v in zip(*rows,strict=True))

    def smoke(self):
        x=np.random.default_rng(5).normal(size=(4,2,256)).astype('f')
        a=self.read(x,np.ones(4))
        b=self.read(x[:1],np.ones(1))
        require(all(np.allclose(v[:1],w,rtol=.001,atol=1.e-5) and np.linalg.norm(w)>0
                    for v,w in zip(a,b,strict=True)),'Cross-packet uncertainty')
        print('METRIC_READY',DIM,flush=True)


def psd(x):
    lam,q=np.linalg.eigh(.5*(x+x.T))
    return (q*lam.clip(0.))@q.T


def shrink_cov(samples,df):
    # Oracle-approximating shrinkage toward the isotropic covariance.
    cov=samples.T@samples/df
    p=cov.shape[0]
    tr=np.trace(cov)
    sq=np.sum(cov*cov)
    num=(1.-2./p)*sq+tr*tr
    den=(df+1.-2./p)*(sq-tr*tr/p)
    alpha=1. if den<=0 else np.clip(num/den,0.,1.)
    return (1.-alpha)*cov+(alpha+1.e-5)*np.eye(p)*(tr/p+1.e-10)


@dataclass(frozen=True)
class Model:
    centers: np.ndarray
    mean: np.ndarray
    between: np.ndarray
    within: np.ndarray
    posterior: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls,data,k=15):
        z,noise,channel=(v.astype(float) for v in data)
        d=z.shape[1]
        require(len(z)%k==0 and len(z)//k>1 and k>=2,'Unbalanced reference data')
        n=len(z)//k
        c=z.reshape(n,k,d).mean(1)
        mu=c.mean(0)
        w=shrink_cov(z-c.repeat(k,axis=0),n*(k-1))
        b=psd(shrink_cov(c-mu,n-1)-w/k)
        gain=np.linalg.solve(b+w/k,b).T
        posterior=psd(b-gain@b)
        centers=mu+(c-mu)@gain.T
        scales=np.array([np.trace(w)/max(float(np.trace(v.mean(0))),1.e-12) for v in (noise,channel)])
        return cls(centers,mu,b,w,posterior,scales)

    def predict(self,data):
        z,noise,channel=(v.astype(float) for v in data)
        v=noise*self.scales[0]
        u=channel*self.scales[1]
        fixed=np.broadcast_to(self.within,v.shape)
        live=np.stack((fixed,(fixed+v)*.5,(fixed+u)*.5,(2.*fixed+v+u)*.25))
        # Delta in Mahalanobis distance relative to a new transmitter drawn from B.
        a=live+self.posterior
        b=live+self.between
        def likelihood(cov,centers):
            q=z[:,None,:]-centers
            L=np.linalg.cholesky(cov)
            x=np.linalg.solve(L,q.transpose(0,2,1)[None])
            return -.5*(x*x).sum(2)-np.log(L.diagonal(axis1=-1,axis2=-2)).sum(-1)[:,:,None]
        out=likelihood(a,self.centers)-likelihood(b,self.mean[None])
        require(np.isfinite(out).all(),'Bad posterior prediction')
        return out.transpose(1,2,0)

    def save(self,path,names,ids,sid):
        with path.open('xb') as f:
            np.savez(f,names=names,ids=ids,sid=sid,version=VERSION,**vars(self))

    @classmethod
    def load(cls,path,names,ids,sid):
        with np.load(path,allow_pickle=False) as f:
            require(tuple(f['names'])==names and tuple(f['ids'])==ids
                    and str(f['sid'])==sid and str(f['version'])==VERSION,'Mismatched predictive model')
            return cls(**{k:f[k] for k in cls.__annotations__})


def part(data,index):
    return tuple(v[index] for v in data)


def design(t,phy,density):
    margin=timeline.lower(t)
    base=field.features(margin,phy.mean(2))[1]
    z=(density-density.mean(1,keepdims=True))/np.sqrt(density.var(1,keepdims=True)+1.e-7)
    m=(margin-margin.mean(1,keepdims=True))/np.sqrt(margin.var(1,keepdims=True)+1.e-7)
    best=margin.argmax(1)
    names=np.arange(len(z))
    normed=np.arcsinh(density)
    overlap=logsumexp(z+m[:,:,None],axis=1)-logsumexp(m,axis=1)[:,None]-logsumexp(z,axis=1)+np.log(z.shape[1])
    stats=np.stack((overlap,z[names,best],z.max(1),(z*m[:,:,None]).mean(1),normed[names,best],
                    normed.max(1)),axis=2)
    return (base,np.column_stack((base,stats.reshape(len(z),-1))),
            *(np.column_stack((base,s)) for s in stats.transpose(1,0,2)))


def learn(data,physical,raw,model_class=Model,calibration_ref=0):
    n=raw.shape[1]
    require(len(data[0])==20*n and raw.shape==(20*n,n,3,2),'Unexpected OOB scores')
    g=field.similarity(physical,physical)
    examples=[]
    labels=[]
    indices=[]
    models=[]
    for b in range(4):
        held=np.tile(BLOCKS==b,n)
        rows=np.flatnonzero(held)
        y=rows//20
        bank=part(data,~held)
        models.append(model_class.fit(bank))
        pairs=g[held][:,~held].reshape(-1,n,15,6)
        scores=raw[held].sum(3)
        other=(y+1+np.arange(len(rows))%(n-1))%n
        positive=np.empty((len(rows),n-1,4))
        negative=np.empty_like(positive)
        for removed in range(n):
            # The omitted TX cannot affect the mean, covariance or class centers
            # of the new likelihood model. Refit once for both types of trials.
            model=model_class.fit(part(bank,np.arange(n*15)//15!=removed))
            for dst,mask in ((positive,other==removed),(negative,y==removed)):
                if mask.any():
                    dst[mask]=model.predict(part(data,rows[mask]))
        for label,drop,z in ((True,other,positive),(False,y,negative)):
            examples.append(design(omit(scores,drop),omit(pairs,drop),z))
            labels.append(np.full(len(y),label))
            indices.append(rows)
    feat=tuple(np.concatenate(group) for group in zip(*examples,strict=True))
    tag=np.concatenate(labels)
    alpha,stats=ensemble.shrink((feat[calibration_ref],feat[1]),tag,np.concatenate(indices))
    return models,tuple(train(x,tag) for x in feat),alpha,stats

def estimate(models,weights,q,v,phys,table):
    n=table.shape[1]
    g=field.similarity(v,phys).reshape(len(table),n,20,6)
    out=[]
    for b,model in enumerate(models):
        density=model.predict(q)
        z=design(np.delete(table.sum(3),b,axis=2),g[:,:,BLOCKS!=b],density)
        out.append(np.column_stack([expit(apply(x,w)) for x,w in zip(z,weights,strict=True)]))
    return np.mean(out,axis=0)


def action(alpha,values,old,anchor,base):
    ref,all_terms,pooled,noise,channel,joint=values.T
    adjust=2.*alpha*(all_terms-ref)
    result=np.column_stack((old+adjust,old+2.*(all_terms-ref),old+2.*(pooled-ref),
              old+2.*(noise-ref),old+2.*(channel-ref),old+2.*(joint-ref),old+2.*(all_terms-pooled),
              2.*all_terms-1.,old,base,anchor+adjust))
    require(result.shape==(len(old),len(ARMS)) and np.isfinite(result).all(),'Invalid response')
    return result


def register(c,root,out,states,cal,reader):
    observations=[]
    physical=[]
    models=[]
    old=0
    for (state,row),(n,sid,_,ids,_,x) in zip(states,support(root.parent,c),strict=True):
        t=perf_counter()
        v=field.measure(x)
        data=reader.read(x,v[-1][:,3])
        with (out/f'geometry-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,version=VERSION,sid=sid,z=data[0],noise=data[1],channel=data[2])
        observations.append(data)
        physical.append(v)
        total=tuple(np.concatenate(z) for z in zip(*observations,strict=True))
        phys=tuple(np.concatenate(z) for z in zip(*physical,strict=True))
        mid=perf_counter()
        raw,_=oob.merge(cal,n,sid,state.ids,old)
        bank,weights,alpha,stats=learn(total,phys,raw)
        checked=[]
        for j,m in enumerate(bank):
            path=out/f'profile-{j}-{n}.npz'
            m.save(path,state.names,state.ids,sid)
            checked.append(Model.load(path,state.names,state.ids,sid))
            row['detector_bytes']+=path.stat().st_size
        file=out/f'cal-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,alpha=alpha,
                     **{f'w{i}':v for i,v in enumerate(weights)})
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names,'Changed calibration')
            models.append((checked,tuple(f[f'w{i}'] for i in range(6)),float(f['alpha']),phys))
        row['detector_bytes']+=file.stat().st_size
        row.update(feature_s=mid-t,fit_s=perf_counter()-mid,**stats)
        print('UNCERTAINTY_READY',n,row['feature_s'],row['fit_s'],alpha,flush=True)
        old=n
    return models


def run(path,config):
    import torch
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_metric' and
            c['policy_run']==ensemble.POLICY[panel(c)==FIRST],'Wrong enrollment condition')
    d,paths=timeline.frozen(root,c)
    cal,field_root=load_inputs(root,c)
    prior=root.parent/c['policy_run']/'osr'
    meta=read(prior/'complete.json')
    require(meta['primary']==ensemble.risk.PRIMARY and meta['base']==field_root.parent.name
            and meta['upstream']==panel(c) and meta['space']==POSITION,'Wrong prior verifier')
    dev,_=replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    reader=Reader(c,dev[0])
    reader.smoke()
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=register(c,root,out,states,cal,reader)
    print('ALL_GEOMETRIES_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet metadata')
        keys,x=f['ids'],f['iq']
    t=perf_counter()
    v=field.measure(x)
    q=reader.read(x,v[-1][:,3])
    prep=perf_counter()-t
    with (out/'blind_geometry.npz').open('xb') as f:
        np.savez(f,ids=keys,z=q[0],noise=q[1],channel=q[2],version=VERSION)
    t=perf_counter()
    first=reader.read(x[:1],v[-1][:1,3])
    b1=perf_counter()-t
    for info,(bank,weights,alpha,phys) in zip(timeline.inputs(root,c,states,d,paths),models,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,ids) and np.array_equal(ids,f['ids']) and tuple(f['names'])==state.names
                    and tuple(f['support_ids'])==state.ids and str(f['sid'])==row['sid']
                    and np.array_equal(f['pred'],p) and np.array_equal(f['anchor'],a)
                    and tuple(f['arms'])==ensemble.risk.ARMS,'Changed name, observation or score')
            old,anchor,base=(f['scores'][:,ensemble.risk.ARMS.index(k)] for k in
                             (ensemble.risk.PRIMARY,'anchor_lr','field'))
        t=perf_counter()
        single=estimate(bank,weights,first,field.measure(x[:1]),phys,table[:1])
        mid=perf_counter()
        values=[]
        for j in range(0,len(x),64):
            ix=slice(j,j+64)
            values.append(estimate(bank,weights,part(q,ix),part(v,ix),phys,table[ix]))
        values=np.concatenate(values)
        require(np.allclose(single,values[:1],atol=1.e-5,rtol=1.e-5),'Nonlocal predictive likelihood')
        result=action(alpha,values,old,anchor,base)
        row.update(B1_detector_s=mid-t+b1,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=state.names,ids=ids,support_ids=state.ids,sid=row['sid'],arms=ARMS,
                     pred=p,anchor=a,scores=result,estimates=values)
        print('METRIC_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(keys),
          stages=[r for _,r in states],upstream=panel(c),base=c['policy_run'],dimension=DIM,
          preparation_s=prep,peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
