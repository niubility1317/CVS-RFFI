"""Per-record differential responses of the frozen encoder, used by OSR only.

An input pullback is evaluated at the received packet. No update, attack,
additional channel realization, running query statistics or parameter gradient.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from . import budget_temporal as timeline,budget_quotient as field,budget_oob as oob
from . import budget_replay as replay
from .budget_information import load_inputs
from .budget_simplex import interval,BLOCKS
from .budget_density import train,apply
from .budget_episode import omit
from .budget_interface import check,POSITION,panel,published,support,original

VERSION='frozen-input-response-v1'
PRIMARY='differential'
ARMS=(PRIMARY,'unanimous','temporal','filter','cubic','relative_energy','local_logit','field','anchor_lr')
SEED=2026123019
DIM=16


def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-10)


def descriptor(x,grad):
    # Inputs are measured complex amplitudes. The derivative has real and imaginary components.
    # For a multiplicative complex perturbation d, d f = Re(sum conj(g) * x * d).
    require(grad.shape==(len(x),DIM,2,256) and np.isfinite(grad).all(),'Bad input differential')
    q=x[:,0].astype(float)+1j*x[:,1]
    g=grad[:,:,0].astype(float)-1j*grad[:,:,1]
    local=(g*q[:,None]).reshape(len(q),DIM,32,8).sum(3)
    def lagged(signal,lags):
        z=[]
        for lag in lags:
            left=max(0,lag)
            right=min(256,256+lag)
            z.append((g[:,:,left:right]*signal[:,None,left-lag:right-lag]).sum(2))
        return np.stack(z,axis=-1)
    p=abs(q)**2
    cubic=q*(p-(p*p).sum(1,keepdims=True)/p.sum(1,keepdims=True).clip(1.e-12))
    def pack(z):
        flat=np.concatenate((z.real,z.imag),axis=2).reshape(len(z),-1)
        return unit(flat)
    # Energy, temporal pullback, linear and cubic memory terms describe the same observation.
    energy=np.log((abs(g)**2).reshape(len(g),DIM,32,8).sum(3)+1.e-14)
    level=unit((energy-energy.mean((1,2),keepdims=True)).reshape(len(x),-1))
    return (pack(local),pack(lagged(q,range(-5,6))),pack(lagged(cubic,range(-2,3))),level)


def rotations(x):
    import torch
    a,b=x[:,0],x[:,1]
    quarter=[(a,b),(-b,a),(-a,-b),(b,-a)]
    scale=np.sqrt(.5).item()
    return torch.stack([v for r,i in quarter for v in (
            torch.stack((r,i),dim=1),torch.stack(((r-i)*scale,(r+i)*scale),dim=1))])


def pullback(reader,iq,probes,device):
    import torch
    from torch.nn.functional import normalize
    x=to_tensor(iq,device,np.float32).requires_grad_(True)
    with torch.enable_grad():
        # Fuse the eight independent phase calls. BatchNorm is frozen in evaluation mode.
        obs=rotations(x).reshape(-1,2,256)
        result=[]
        with reader.core.id_backbone.register_forward_hook(lambda _m,_a,y:result.append(y)):
            fused=reader.features(obs)
        require(len(result)==1,'Expected one frozen PAMF encoder call')
        f=(fused,*(result[0][key] for key in ('t_emb','f_emb','pa_local')))
        require(all(v.shape==(len(obs),160) and v.requires_grad for v in f),'No frozen input derivative')
        # Four fixed projections per branch. A sum over B produces separate gradients
        # because the frozen feature function is block diagonal in the packet index.
        pooled=torch.stack([normalize(v,dim=1).reshape(8,len(iq),160).mean(0) for v in f])
        z=torch.einsum('cbd,crd->crb',pooled,probes).reshape(DIM,len(iq))
        deriv=[torch.autograd.grad(z[j].sum(),x,retain_graph=(j!=DIM-1))[0] for j in range(DIM)]
    return to_numpy(torch.stack(deriv,1),np.float32)


class Reader:
    def __init__(self,reader,c,device='cuda:0'):
        require(c['directions']==DIM and c['sensitivity_seed']==SEED and c['microbatch']==4,
                'Wrong directional estimator')
        require(not reader.training and not any(p.requires_grad for p in reader.parameters()),
                'Frozen inference only')
        self.reader=reader
        self.device=device
        self.batch=c['microbatch']
        vec=np.random.default_rng(SEED).choice([-1.,1.],size=(4,4,160))/np.sqrt(160.)
        self.probes=to_tensor(vec,device,np.float32)

    def read(self,x):
        require(x.ndim==3 and x.shape[1:]==(2,256) and np.isfinite(x).all(),'Bad received observations')
        parts=[]
        for i in range(0,len(x),self.batch):
            iq=x[i:i+self.batch]
            # A fixed operator shape avoids shape-dependent subgradients at max-pool ties.
            padded=iq if len(iq)==self.batch else np.concatenate((iq,np.repeat(iq[-1:],self.batch-len(iq),axis=0)))
            g=pullback(self.reader,padded,self.probes,self.device)[:len(iq)]
            parts.append(descriptor(iq,g))
        values=tuple(np.concatenate(col) for col in zip(*parts,strict=True))
        require(all(np.isfinite(t).all() for t in values) and
                all(p.grad is None for p in self.reader.parameters()),'Encoder state changed')
        return values

    def smoke(self):
        x=np.random.default_rng(0).normal(size=(4,2,256)).astype('f')
        # Identical microbatch size, change every other sample to test locality.
        a=self.read(x)
        x[1:]=-2.*x[1:]
        b=self.read(x)
        require(all(np.allclose(v[0],w[0],rtol=2.e-4,atol=2.e-5) and
                    np.linalg.norm(v[0])>.9 for v,w in zip(a,b,strict=True)),
                'Cross-record differential or unusable signature')
        print('DIFFERENTIAL_SMOKE_PASS',[v.shape[1] for v in a],flush=True)


def similarity(x,y):
    return np.stack([a@b.T for a,b in zip(x,y,strict=True)],axis=2)


def design(scores,physical,response):
    t=timeline.lower(scores)
    base=field.features(t,physical.mean(2))[1]
    # Probe-local competing names. The withheld transmitter has already been removed.
    def norm(x):
        return (x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1.e-8)
    z=norm(t)
    best=t.argmax(1)
    i=np.arange(len(t))
    def stats(kernel):
        s=norm(kernel)
        align=logsumexp(z[:,:,None]+s,axis=1)-logsumexp(z,axis=1)[:,None]-logsumexp(s,axis=1)+np.log(z.shape[1])
        return np.stack((align,s[i,best],s.max(1),(z[:,:,None]*s).mean(1),kernel[i,best]),axis=2)
    local=np.concatenate((stats(response.mean(2)),stats(np.partition(response,-3,axis=2)[:,:,-3:].mean(2))),axis=2)
    return (base,np.column_stack((base,local.reshape(len(z),-1))),
            *(np.column_stack((base,s)) for s in local.transpose(1,0,2)))


def learn(physical,signals,raw):
    n=raw.shape[1]
    require(raw.shape==(20*n,n,3,2) and len(signals[0])==20*n,'Unmatched enrollment traces')
    g=field.similarity(physical,physical)
    v=similarity(signals,signals)
    trials=[]
    labels=[]
    for b in range(4):
        held=np.tile(BLOCKS==b,n)
        y=np.flatnonzero(held)//20
        a=raw[held].sum(3)
        p=g[held][:,~held].reshape(-1,n,15,6)
        d=v[held][:,~held].reshape(-1,n,15,4)
        other=(y+1+np.arange(len(y))%(n-1))%n
        for j,removed in enumerate((other,y)):
            trials.append(design(omit(a,removed),omit(p,removed),omit(d,removed)))
            labels.append(np.full(len(y),j==0))
    return tuple(train(np.concatenate(z),np.concatenate(labels)) for z in zip(*trials,strict=True))


@dataclass(frozen=True)
class Detector:
    signature: tuple
    fit: tuple
    physical: tuple

    @classmethod
    def load(cls,path,state,sid,physical):
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names and str(f['sid'])==sid,'Wrong differential model')
            return cls(tuple(f[f'd{i}'] for i in range(4)),tuple(f[f'w{i}'] for i in range(6)),physical)

    def logits(self,phys,signatures,table):
        n=table.shape[1]
        q=field.similarity(phys,self.physical).reshape(len(table),n,20,6)
        d=similarity(signatures,self.signature).reshape(len(table),n,20,4)
        output=[]
        for b in range(4):
            z=design(np.delete(table.sum(3),b,axis=2),q[:,:,BLOCKS!=b],d[:,:,BLOCKS!=b])
            output.append(np.column_stack([apply(t,w) for t,w in zip(z,self.fit,strict=True)]))
        return np.stack(output,axis=1)

def decisions(values,old):
    change=values[:,:,1:]-values[:,:,:1]
    gain=change.mean(1)
    s=old[:,None]+np.tanh(.5*gain)
    safe=old+np.tanh(.5*interval(change[:,:,0]))
    result=np.column_stack((s[:,0],safe,s[:,1:],values[:,:,1].mean(1),old,s[:,0]))
    require(result.shape==(len(old),len(ARMS)) and np.isfinite(result).all(),'Invalid benefit')
    return result


def part(x,ix):
    return tuple(v[ix] for v in x)


def calibrate(root,c,out,cal,states,reader):
    wave=[]
    features=[]
    models=[]
    last=0
    for (n,sid,_,_,_,x),(state,row) in zip(support(root.parent,c),states,strict=True):
        tick=perf_counter()
        wave.append(x)
        features.append(reader.read(x))
        signals=tuple(np.concatenate(z) for z in zip(*features,strict=True))
        physical=field.measure(np.concatenate(wave))
        raw,_=oob.merge(cal,n,sid,state.ids,last)
        coeff=learn(physical,signals,raw)
        path=out/f'response-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,
                     **{f'd{i}':v for i,v in enumerate(signals)},**{f'w{i}':w for i,w in enumerate(coeff)})
        models.append(Detector.load(path,state,sid,physical))
        row['detector_bytes']+=path.stat().st_size
        row.update(fit_s=perf_counter()-tick,new_packets=len(x))
        print('INPUT_RESPONSE_FROZEN',n,len(x),row['fit_s'],flush=True)
        last=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_differential','Wrong inference family')
    d,paths=timeline.frozen(root,c)
    cal,prior=load_inputs(root,c)
    api=published(rt['project'],c,'scalr_pooled_run')
    dev,_=replay.device(c,rt,api)
    reader=Reader(dev[0],c)
    reader.smoke()
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=calibrate(root,c,out,cal,states,reader)
    print('ALL_RESPONSES_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet information')
        keys,x=f['ids'],f['iq']
    tick=perf_counter()
    v=field.measure(x)
    observed=reader.read(x)
    preparation_s=perf_counter()-tick
    with (out/'blind_response.npz').open('xb') as f:
        np.savez(f,ids=keys,version=VERSION,**{f'd{i}':val for i,val in enumerate(observed)})
    tick=perf_counter()
    single=reader.read(x[:1])
    single_cost=perf_counter()-tick
    print('INPUT_RESPONSE_PREDICTED',len(x),preparation_s,flush=True)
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
        one=decisions(model.logits(field.measure(x[:1]),single,table[:1]),old[:1])
        mid=perf_counter()
        output=[]
        for j in range(0,len(x),96):
            ix=slice(j,j+96)
            output.append(model.logits(part(v,ix),part(observed,ix),table[ix]))
        logits=np.concatenate(output)
        scores=decisions(logits,old)
        require(np.allclose(one,scores[:1],rtol=2.e-4,atol=2.e-5),'Cross-packet coupling')
        row.update(B1_detector_s=mid-t+single_cost,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,sid=row['sid'],support_ids=state.ids,
                     pred=p,anchor=a,scores=scores,arms=ARMS,logits=logits)
        print('DIFFERENTIAL_DECISIONS',n,row['detector_s'],flush=True)
    import torch
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in states],upstream=panel(c),base=c['detector_run'],
          preparation_s=preparation_s,directions=DIM,seed=SEED,frozen_parameters=True,
          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
