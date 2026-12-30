"""Identity-held-out registration of a proper open-list probability model.

A transmitter never appears on either side of a training pair for the network
responsible for its calibration predictions. No query labels or group metadata.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
import torch
from torch import nn
from scipy.special import expit,logsumexp,softmax

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_hit as hit,budget_replay as replay,budget_nomination as nom
from . import budget_episode as episode,budget_quotient as field,budget_temporal as timeline
from . import budget_differential as diff,budget_committee as models,budget_shrink as risk
from .budget_interface import check,panel,POSITION,published,support,FIRST
from .budget_density import apply

PRIMARY='identity_held'
ARMS=(PRIMARY,'direct_update','unconditional','member_gain','member_alone','mean_logits',
      'signature','prior','field','anchor_lr')
VERSION='identity-held-open-list-v1'


def comparison(x,phy,grad,views,f,g):
    return np.concatenate((episode.evidence(x,views),field.similarity(phy,f),
                           diff.similarity(grad,g)),axis=2).astype('f')


def split_pairs(q,n):
    require(q.shape==(20*n,20*n,20),'Unmatched pair evidence')
    result=np.empty((20*n,n,10,20),dtype='f')
    for k in (0,1):
        valid=np.arange(len(q))%20//10==k
        result[valid]=q[valid][:,~valid].reshape(-1,n,10,20)
    return result


def training_subset(signals,noise,fold):
    n=signals.shape[1]
    require(signals.shape==(n*20,n,10,20) and len(noise)==n*20 and fold in (0,1,2) and n>=6,
            'Expected complete K20 pairs')
    train=np.arange(n)%3!=fold
    selected=np.flatnonzero(np.repeat(train,20))
    x=signals[selected][:,train]
    y=np.arange(len(x))//20
    noise=noise[selected]
    groups=[]
    for slot in (0,1):
        indices=np.flatnonzero(np.arange(len(x))%20//10==slot)
        order=indices[np.argsort(noise[indices],kind='stable')]
        groups.extend(np.split(order,2))
    require(np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(x))),'Split lost a support')
    return x,y,groups


class OpenList(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.identity=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,12))
        self.scorer=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    @staticmethod
    def pool(x,dim):
        average=x.mean(dim)
        scale=torch.sqrt(((x-average.unsqueeze(dim))**2).mean(dim)+1.e-5)
        return torch.cat((average,scale,x.amax(dim)),dim=-1)

    def forward(self,signals):
        # Only the current probe and retained references determine this normalization.
        mu=signals.mean((1,2),keepdim=True)
        scale=torch.sqrt(((signals-mu)**2).mean((1,2),keepdim=True)+1.e-5)
        z=self.pair(torch.cat((signals,(signals-mu)/scale),dim=3))
        c=self.identity(self.pool(z,2))
        common=self.pool(c,1).unsqueeze(1).expand(-1,c.shape[1],-1)
        return self.scorer(torch.cat((c,common),dim=2)).squeeze(2)


def remove(v,idx):
    keep=torch.arange(v.shape[1],device=v.device)[None,:]!=idx[:,None]
    return v[keep].reshape(len(idx),v.shape[1]-1,10,20)


@dataclass
class Member:
    network: object
    mean: np.ndarray
    scale: np.ndarray

    def tensor(self,data):
        x=np.clip((data-self.mean)/self.scale,-6.,6.)
        return to_tensor(np.ascontiguousarray(x),next(self.network.parameters()).device,np.float32)

    @torch.inference_mode()
    def logits(self,data):
        return to_numpy(self.network(self.tensor(data)),np.float64)


def fit(signals,noise,fold,steps,seed,device):
    x,y,groups=training_subset(signals,noise,fold)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mean=x.mean((0,1,2),dtype=float).astype('f')
    sd=x.std((0,1,2),dtype=float).clip(1.e-6).astype('f')
    member=Member(OpenList().to(device),mean,sd)
    data=member.tensor(x)
    net=member.network
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0003)
    n=x.shape[1]
    trace=[]
    for _ in range(steps):
        # A quarter of each batch comes from each enrollment half / measured-noise group.
        ids=np.concatenate([rng.choice(g,size=16,replace=len(g)<16) for g in groups])
        labels=y[ids]
        neg=(labels+rng.integers(1,n,len(labels)))%n
        target=labels-(neg<labels)
        true=to_tensor(labels,device,np.int64)
        other=to_tensor(neg,device,np.int64)
        found=to_tensor(target,device,np.int64)
        batch=data.index_select(0,to_tensor(ids,device,np.int64))
        known=remove(batch,other)
        absent=remove(batch,true)
        raw=net(torch.cat((known,absent),dim=0))-np.log(n-1)
        logits=torch.cat((raw,raw.new_zeros((len(raw),1))),dim=1)
        tags=torch.cat((found,torch.full_like(found,n-1)))
        losses=nn.functional.cross_entropy(logits,tags,reduction='none').reshape(2,4,16).mean((0,2))
        loss=torch.logsumexp(losses,dim=0)-np.log(4.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append(loss.detach())
    trace=to_numpy(torch.stack(trace),np.float64)
    require(np.isfinite(trace).all() and len(trace)==steps,'Nonfinite training objective')
    net.eval().requires_grad_(False)
    return member,[float(trace[:8].mean()),float(trace[-8:].mean())]


def design(terms,logits,choice=None):
    base,p,_=nom.descriptors(terms,choice)
    n=terms.shape[1]
    i=np.arange(len(p))
    logmass=logsumexp(logits,axis=1)-np.log(n)
    lp=logits-logsumexp(logits,axis=1,keepdims=True)
    prob=softmax(logits,axis=1)
    ordered=np.sort(logits,axis=1)
    new=np.column_stack((logmass,expit(logmass),lp[i,p],prob[i,p],ordered[:,-1]-ordered[:,-2],
                         -(prob*lp).sum(1)/np.log(n),logits[i,p]-np.log(n),p==logits.argmax(1)))
    return base,np.column_stack((base,new)),p


def cross_validation(data,pairs,noise,c,device):
    n=data.shape[1]
    y=np.arange(len(data))//20
    other=(y+1+np.arange(len(y))%(n-1))%n
    held=np.empty((len(y),2,n-1))
    nets=[]
    traces=[]
    for k in range(3):
        member,trace=fit(pairs,noise,k,c['steps'],c['verifier_seed']+k,device)
        test=y%3==k
        for j,dropped in enumerate((other,y)):
            held[test,j]=member.logits(episode.omit(pairs[test],dropped[test]))
        nets.append(member)
        traces.append(trace)
    positive=design(episode.omit(data,other),held[:,0])
    negative=design(episode.omit(data,y),held[:,1])
    target=np.r_[positive[2]==(y-(other<y)),np.zeros(len(y),bool)].astype(float)
    indices=np.tile(np.arange(len(y)),2)
    x=tuple(np.concatenate([positive[i],negative[i]]) for i in range(2))
    # Distinguish membership and right-name utility. A separate TX holdout at the
    # calibration layer measures whether the incremental evidence helps both halves.
    membership=np.repeat([1.,0.],len(y))
    weights=tuple(hit.fit(z,t) for t in (target,membership) for z in x)
    pred=np.empty((len(target),2))
    for i in range(n):
        valid=indices//20==i
        for k,v in enumerate(x):
            w=hit.fit(v[~valid],target[~valid])
            pred[valid,k]=expit(apply(v[valid],w))
    delta=pred[:,1]-pred[:,0]
    residual=target-pred[:,0]
    def means(v):
        return np.array([v[indices%20//10==i].mean() for i in range(2)])
    alpha=risk.worst_risk(means(delta*delta),means(delta*residual))
    info=dict(alpha=alpha,loss_progress=traces,brier_base=means(residual**2).tolist(),
              brier_aug=means((residual-delta)**2).tolist(),brier_final=means((residual-alpha*delta)**2).tolist())
    return nets,weights,alpha,info

def train(c,root,out,states,controls,api,device):
    source,_,_,cal,_,sig,held=controls
    refs=[]
    previous=0
    activations=[]
    wave=[]
    for (stage,row),(n,sid,_,ids,_,x) in zip(states,support(root.parent,c),strict=True):
        t=perf_counter()
        with np.load(source/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and tuple(f['names'])==stage.names and np.array_equal(f['ids'],ids)
                    and np.array_equal(f['a_observed_iq'],x),'Wrong packet or announced roster')
            a,b=({k[2:]:f[k] for k in f if k.startswith(pre)} for pre in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        activations.append(api.protected.views(a,b))
        wave.append(x)
        values=tuple(np.concatenate(t) for t in zip(*activations,strict=True))
        data,v,h=hit.trials((cal,sig,held),stage,row,np.concatenate(wave),previous)
        pairs=split_pairs(comparison(values,v,h,values,v,h),n)
        nets,weights,alpha,info=cross_validation(data,pairs,v[-1][:,3],c,device)
        file=out/f'network-{n}.npz'
        payload={}
        for k,member in enumerate(nets):
            payload[f'mean{k}']=member.mean
            payload[f'scale{k}']=member.scale
            payload.update({f'net{k}_{name}':to_numpy(w,np.float32) for name,w in member.network.state_dict().items()})
        with file.open('xb') as f:
            np.savez(f,version=VERSION,sid=sid,names=stage.names,ids=stage.ids,alpha=alpha,
                     **{f'w{i}':z for i,z in enumerate(weights)},**payload)
        with np.load(file,allow_pickle=False) as f:
            require(str(f['sid'])==sid and str(f['version'])==VERSION and tuple(f['names'])==stage.names
                    and tuple(f['ids'])==stage.ids,'Changed trial data')
            restored=[]
            for k in range(3):
                net=OpenList().to(device).eval().requires_grad_(False)
                net.load_state_dict({name:to_tensor(f[f'net{k}_{name}'],device,np.float32)
                                     for name in net.state_dict()},strict=True)
                restored.append(Member(net,f[f'mean{k}'],f[f'scale{k}']))
            refs.append((values,v,h,restored,tuple(f[f'w{i}'] for i in range(4)),float(f['alpha'])))
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-t,steps=c['steps'],models=len(nets),
                   net_parameters=sum(p.numel() for p in nets[0].network.parameters()),**info)
        print('TRANSFER_NETWORKS_FROZEN',n,row['fit_s'],alpha,info['loss_progress'],flush=True)
        previous=n
    return refs


def decisions(ref,signal,physical,gradient,table,closed,p,a,prior,anchor,baseline,signature):
    v,phys,grad,nets,weights,alpha=ref
    n=table.shape[1]
    m=len(p)
    pair=comparison(signal,physical,gradient,v,phys,grad).reshape(m,n,20,20)
    # Re-evaluate each K10 view separately. Average over folds and both reference halves.
    result=[]
    for b in range(2):
        start=b*10
        q=pair[:,:,start:start+10,:]
        raw=table[:,:,2*b:2*b+2,:]
        z=nom.observed(closed,raw,q[:,:,:,10:16],q[:,:,:,16:])
        corresponding=z[:,:,[1,0,*range(2,z.shape[2])]]
        for net in nets:
            logits=net.logits(q)
            base,x,_=design(z,logits,p)
            other,alt,_=design(corresponding,logits,a)
            def gain(u,v,idx):
                return expit(apply(v,weights[idx+1]))-expit(apply(u,weights[idx]))
            mass=logsumexp(logits,axis=1)-np.log(n)
            result.append(np.column_stack((gain(base,x,0),gain(base,x,2),gain(other,alt,0),
                             expit(mass),mass,expit(apply(x,weights[1])))))
    delta,member,alt,prob,logit,chance=np.mean(result,axis=0).T
    out=np.column_stack((prior+2.*alpha*delta,prior+2.*delta,2.*chance-1.,prior+2.*member,
                         2.*prob-1.,prior+np.tanh(.5*logit),signature,prior,baseline,anchor+2.*alpha*alt))
    require(out.shape==(m,len(ARMS)) and np.isfinite(out).all(),'Nonfinite committee output')
    return out


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_transfer_set' and c['policy_run']==models.POLICY[panel(c)==FIRST]
            and (c['verifier_seed'],c['steps'],c['folds'])==(2026123031,384,3),'Wrong transfer experiment')
    controls=hit.sources(root,c)
    source,d,paths,_,_,sig,_=controls
    previous=root.parent/c['policy_run']/'osr'
    meta=read(previous/'complete.json')
    require(meta['primary']==risk.PRIMARY and meta['signature']==c['signature_run']
            and meta['upstream']==panel(c) and meta['space']==POSITION,'Changed reference')
    api=published(rt['project'],c,'scalr_pooled_run')
    replay.device(c,rt,api)
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    refs=train(c,root,out,states,controls,api,'cuda:0')
    print('ALL_TRANSFER_MODELS_FROZEN',flush=True)
    audit(root,c,api,states,controls,refs,out,decisions,ARMS,PRIMARY)


def audit(root,c,api,states,controls,refs,out,readout,arms,primary,*,network_control=None):
    source,d,paths,_,_,sig,_=controls
    previous=root.parent/c['policy_run']/'osr'
    keys,obs=replay.observations(root,source,states[-1][0].ids)
    views=api.protected.views(*obs)
    physical=field.measure(obs[0]['observed_iq'])
    with np.load(sig/'blind_response.npz',allow_pickle=False) as f:
        require(np.array_equal(f['ids'],keys) and str(f['version'])==diff.VERSION,'Wrong input response')
        grad=tuple(f[f'd{i}'] for i in range(4))
    for info,ref in zip(timeline.inputs(root,c,states,d,paths),refs,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        def read_scores(folder):
            with np.load(folder/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(keys,ids) and np.array_equal(ids,f['ids'])
                        and tuple(f['support_ids'])==state.ids and tuple(f['names'])==state.names
                        and str(f['sid'])==row['sid'] and np.array_equal(f['pred'],p)
                        and np.array_equal(f['anchor'],a),'Mismatched nomination or evidence')
                if folder==source:
                    return np.stack((f['upstream'],f['pre_rank']),axis=2)
                if folder==network_control:
                    require(tuple(f['arms'])==ARMS,'Wrong held-network comparison')
                    return f['scores'][:,0],f['scores'][:,ARMS.index('anchor_lr')]
                require(tuple(f['arms'])==risk.ARMS,'Wrong decision family')
                return tuple(f['scores'][:,risk.ARMS.index(k)] for k in (risk.PRIMARY,'anchor_lr','field','signature'))
        closed=read_scores(source)
        control=read_scores(previous)
        if network_control is not None:
            control+=read_scores(network_control)
        def predict(ix):
            part=lambda values:tuple(v[ix] for v in values)
            return readout(ref,part(views),part(physical),part(grad),table[ix],closed[ix],p[ix],a[ix],*part(control))
        tic=perf_counter()
        first=predict(slice(0,1))
        mid=perf_counter()
        scores=np.concatenate([predict(slice(j,j+64)) for j in range(0,len(ids),64)])
        require(np.allclose(first,scores[:1],atol=3.e-5,rtol=3.e-5),'Inter-packet dependence')
        row.update(B1_detector_s=mid-tic,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=keys,names=state.names,sid=row['sid'],support_ids=state.ids,
                     arms=arms,pred=p,anchor=a,scores=scores)
        print('TRANSFER_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=arms,primary=primary,
          packets=len(keys),stages=[r for _,r in states],upstream=panel(c),base=c['policy_run'],
          network_control=network_control.parent.name if network_control is not None else None,
          peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
