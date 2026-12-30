"""Measure how much an individual enrolled identity explains the current observation."""
from time import perf_counter
import sys

import numpy as np
import torch
from scipy.special import expit,logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_hit as hit,budget_replay as replay,budget_nomination as nom
from . import budget_episode as episode,budget_temporal as timeline
from . import budget_committee as models,budget_shrink as risk,budget_transfer_set as network
from .budget_interface import check,panel,POSITION,published,support,FIRST
from .budget_density import apply

PRIMARY='conditional_contribution'
ARMS=(PRIMARY,'full_update','without_deletion','pure_deletion','only_membership',
      'only_naming','local_utility','signature','prior','field','anchor_lr')
VERSION='conditional-recomputation-v1'
FROZEN={True:'20261230-phase2-osr-budget-wisig-s2026092701-r299',
        False:'20261230-phase2-osr-budget-wisig-s2026092701-r300'}


@torch.inference_mode()
def influence(net,signal):
    # Re-run normalization, pooling and context for every reduced list.
    x=net.tensor(signal)
    m,n=x.shape[:2]
    full=net.network(x)
    score=torch.logsumexp(full,dim=1)-np.log(n)
    ids=torch.arange(n,device=x.device)
    keep=ids.repeat(n,1)[~torch.eye(n,dtype=torch.bool,device=x.device)].reshape(n,n-1)
    values=[]
    for j in range(0,n,4):
        sub=x[:,keep[j:j+4]].reshape(-1,n-1,10,20)
        logits=net.network(sub)
        absent=(torch.logsumexp(logits,dim=1)-np.log(n-1)).reshape(m,-1)
        values.append(score[:,None]-absent)
    return to_numpy(full,np.float64),to_numpy(torch.cat(values,dim=1),np.float64)


def inputs(terms,features,p=None):
    raw,delta=features
    simple,ordinary,choice=network.design(terms,raw,p)
    i=np.arange(len(delta))
    full=np.sort(delta,axis=1)
    z=(delta-delta.mean(1,keepdims=True))/np.sqrt(delta.var(1,keepdims=True)+1.e-7)
    w=terms[:,:,2]
    v=(w-w.mean(1,keepdims=True))/np.sqrt(w.var(1,keepdims=True)+1.e-7)
    best=v.argmax(1)
    interaction=np.column_stack((delta[i,choice],delta[i,best],delta.std(1),delta.mean(1),
                   full[:,-1],full[:,-1]-full[:,-2],z[i,choice],z[i,best],(v*z).mean(1),
                   choice==delta.argmax(1),best==delta.argmax(1)))
    return (simple,ordinary,np.column_stack((ordinary,interaction))),choice


def candidates(nets,x,pairs,y,dropped=None):
    if dropped is not None:
        pairs=episode.omit(pairs,dropped)
        x=episode.omit(x,dropped)
    outputs=[np.empty(x.shape[:2]),np.empty(x.shape[:2])]
    for k,net in enumerate(nets):
        test=y%3==k
        for dest,part in zip(outputs,influence(net,pairs[test]),strict=True):
            dest[test]=part
    return inputs(x,outputs)


def heads(known,member,hit_y,member_y,active):
    weights=[]
    for x,z in zip(known,member,strict=True):
        # h is learned on the actual, complete K10 gallery; no synthetic deletion here.
        a=hit.fit(x[active],hit_y[active])
        include=np.tile(active,2)
        b=hit.fit(z[include],member_y[include])
        weights.extend((a,b))
    return weights


def probabilities(v,weights):
    return np.stack([np.column_stack([expit(apply(data,w)) for w in weights[2*j:2*j+2]])
                     for j,data in enumerate(v)],axis=1)


def advantage(values):
    h,k=values[:,:,0],values[:,:,1]
    return k*(1.+h)-1.


def calibrate(nets,x,pairs):
    n=x.shape[1]
    y=np.arange(len(x))//20
    other=(y+1+np.arange(len(y))%(n-1))%n
    known,p=candidates(nets,x,pairs,y)
    retained,pp=candidates(nets,x,pairs,y,other)
    removed,_=candidates(nets,x,pairs,y,y)
    member=tuple(np.concatenate((a,b)) for a,b in zip(retained,removed,strict=True))
    accurate=(p==y).astype(float)
    present=np.repeat([1.,0.],len(x))
    value=np.r_[(pp==y-(other<y)).astype(float),-np.ones(len(x))]
    oof=np.empty((len(value),3))
    for j in range(n):
        valid=y==j
        weights=heads(known,member,accurate,present,~valid)
        ids=np.tile(valid,2)
        oof[ids]=advantage(probabilities([v[ids] for v in member],weights))
    change=oof[:,2]-oof[:,0]
    residual=value-oof[:,0]
    def means(a):
        return a.reshape(2,n,2,10).mean((0,1,3))
    alpha=risk.worst_risk(means(change*change),means(change*residual))
    stats=dict(alpha=alpha,loss_base=means(residual**2).tolist(),
               loss_live=means((residual-alpha*change)**2).tolist())
    return heads(known,member,accurate,present,np.ones(len(x),bool)),alpha,stats


def load_networks(ref,n,sid,stage,device):
    members=[]
    with np.load(ref/f'network-{n}.npz',allow_pickle=False) as f:
        require(str(f['sid'])==sid and str(f['version'])==network.VERSION and tuple(f['names'])==stage.names
                and tuple(f['ids'])==stage.ids,'Wrong held identity models')
        for k in range(3):
            net=network.OpenList().to(device).eval().requires_grad_(False)
            net.load_state_dict({name:to_tensor(f[f'net{k}_{name}'],device,np.float32)
                                for name in net.state_dict()},strict=True)
            members.append(network.Member(net,f[f'mean{k}'],f[f'scale{k}']))
    return members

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
        nets=load_networks(trained,n,sid,stage,device)
        weights,alpha,info=calibrate(nets,terms,network.split_pairs(pair,n))
        path=out/f'influence-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,version=VERSION,names=stage.names,ids=stage.ids,alpha=alpha,sid=sid,
                     **{f'w{i}':w for i,w in enumerate(weights)})
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['names'])==stage.names
                    and tuple(f['ids'])==stage.ids,'Mismatched readout')
            references.append((v,phys,grad,nets,[f[f'w{j}'] for j in range(6)],float(f['alpha'])))
        row['detector_bytes']+=path.stat().st_size
        row.update(fit_s=perf_counter()-t,**info)
        last=n
        print('CONTRIBUTION_FROZEN',n,info,flush=True)
    return references


def decisions(ref,signal,physical,gradient,table,closed,p,a,prior,anchor,baseline,signature):
    v,phys,grad,nets,weights,alpha=ref
    m,n=table.shape[:2]
    pair=network.comparison(signal,physical,gradient,v,phys,grad).reshape(m,n,20,20)
    scores=[]
    alternatives=[]
    for b in range(2):
        q=pair[:,:,b*10:b*10+10]
        raw=table[:,:,2*b:2*b+2]
        z=nom.observed(closed,raw,q[:,:,:,10:16],q[:,:,:,16:])
        other=z[:,:,[1,0,*range(2,z.shape[2])]]
        for net in nets:
            features=influence(net,q)
            scores.append(probabilities(inputs(z,features,p)[0],weights))
            alternatives.append(advantage(probabilities(inputs(other,features,a)[0],weights)))
    fields=np.stack(scores)
    result=np.mean([advantage(t) for t in scores],axis=0)
    alt=np.mean(alternatives,axis=0)
    gain=result[:,2]-result[:,0]
    h0,k0=fields[:,:,0,0],fields[:,:,0,1]
    h1,k1=fields[:,:,2,0],fields[:,:,2,1]
    out=np.column_stack((prior+alpha*gain,prior+gain,prior+result[:,1]-result[:,0],
            prior+result[:,2]-result[:,1],prior+((k1-k0)*(1.+h0)).mean(0),
            prior+(k0*(h1-h0)).mean(0),result[:,2],signature,prior,baseline,
            anchor+alpha*(alt[:,2]-alt[:,0])))
    require(np.isfinite(out).all() and out.shape==(m,len(ARMS)),'Nonfinite contribution')
    return out


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_influence_set'
            and c['network_run']==FROZEN[panel(c)==FIRST]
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
    print('ALL_CONTRIBUTIONS_FROZEN',flush=True)
    network.audit(root,c,api,states,controls,refs,out,decisions,ARMS,PRIMARY)


if __name__=='__main__':
    run(*sys.argv[1:])
