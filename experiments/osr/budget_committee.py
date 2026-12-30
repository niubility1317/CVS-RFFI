"""Additional, frozen source-model agreement for the independent wireless verifier.

Each source network has its own coordinate system. Only within-network
comparisons are pooled. The accepted name remains the caller's R148 proposal.
"""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.special import expit,logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from . import budget_temporal as timeline,budget_quotient as field,budget_oob as oob
from . import budget_replay as replay,budget_shrink as risk
from .budget_information import load_inputs
from .budget_differential import rotations
from .budget_simplex import BLOCKS
from .budget_density import train,apply
from .budget_episode import omit
from .budget_interface import check,POSITION,panel,published,support,original,FIRST

VERSION='frozen-consensus-v1'
SEEDS=(2026092701,2026092702,2026092703,2026092704)
PRIMARY='frozen_consensus'
ARMS=(PRIMARY,'unshrunk','mean_models','dispersion','phase_harmonics','first_network',
      'all_features','prior','field','anchor_lr')
POLICY={True:'20261230-phase2-osr-budget-wisig-s2026092701-r287',
        False:'20261230-phase2-osr-budget-wisig-s2026092701-r288'}


def encode(reader,iq,device):
    import torch
    from torch.nn.functional import normalize
    with torch.no_grad():
        x=to_tensor(iq,device,np.float32)
        batch=rotations(x).reshape(-1,2,256)
        values=[]
        with reader.core.id_backbone.register_forward_hook(lambda m,a,v:values.append(v)):
            f=reader.features(batch)
        require(len(values)==1,'Wrong frozen observation')
        paths=torch.stack([f,*(values[0][k] for k in ('t_emb','f_emb','pa_local'))],axis=1)
        require(paths.shape==(8*len(iq),4,160),'Expected four frozen outputs')
        phases=normalize(paths.reshape(8,len(iq),4,160),dim=3)
        # A global eighth-turn only multiplies each harmonic by a unit phase.
        spectrum=torch.fft.fft(phases,dim=0)[:3].permute(1,2,0,3)
        return normalize(spectrum,dim=-1,eps=1.e-6)


class Encoders:
    def __init__(self,c,rt,api):
        import torch
        from experiments.pamf_phase2_practical.trisig_source import load
        require(tuple(c['encoders'])==SEEDS,'Unexpected encoder set')
        dev,_=replay.device(c,rt,api)
        self.networks=[dev[0]]
        self.sizes=[]
        for seed in SEEDS:
            folder=Path(rt['PAMF_sources'][str(seed)])
            stamp=read(folder/'complete.json')
            require(stamp['initialization']=='same_contract_scratch20_own10_own20' and
                    stamp['ancestors']==[str(folder/f'segment{e}') for e in (20,30,50)]
                    and stamp['config']['no_cross_contract_checkpoint'],'Training contract changed')
            if seed!=c['seed']:
                self.networks.append(load(rt,seed,'cuda:0')['reader'])
            net=self.networks[-1]
            require(not net.training and all(not p.requires_grad for p in net.parameters()),
                    'All feature extractors must be frozen')
            self.sizes.append(dict(seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                state_bytes=sum(p.numel()*p.element_size() for p in net.state_dict().values()),
                checkpoint_bytes=(folder/'final_ssdg.pth').stat().st_size))
        sample=np.random.default_rng(11).normal(size=(16,2,256)).astype('f')
        a=self.read(sample)
        sample[1:]=sample[1:]*-.7
        b=self.read(sample)
        require(np.allclose(a[0],b[0],atol=1.e-5,rtol=1.e-4),'Other packets affect the representation')
        print('FROZEN_ENCODERS_PASS',self.sizes,flush=True)

    def read(self,iq):
        import torch
        require(iq.shape==(len(iq),2,256) and np.isfinite(iq).all(),'One received record per row')
        z=[]
        for j in range(0,len(iq),16):
            raw=iq[j:j+16]
            padded=(raw if len(raw)==16 else np.concatenate((raw,np.repeat(raw[-1:],16-len(raw),axis=0))))
            item=torch.stack([encode(net,padded,'cuda:0') for net in self.networks],axis=1)
            z.append(to_numpy(item[:len(raw)].contiguous(),np.complex64))
        out=np.concatenate(z)
        require(np.isfinite(out).all(),'Nonfinite source features')
        return out


def similarities(x,y,device='cuda:0'):
    """Return only within-seed real cosine or squared complex coherence."""
    import torch
    require(x.shape[1:]==y.shape[1:]==(4,4,3,160),'Incompatible C8 coordinates')
    def stack(z):
        return to_tensor(z,device,np.complex64).reshape(len(z),48,160).transpose(0,1)
    gram=torch.bmm(stack(x),stack(y).conj().transpose(1,2))
    gram=gram.permute(1,2,0).reshape(len(x),len(y),4,4,3)
    first=gram[...,0].real
    high=gram[...,1:].abs().square().mean(dim=-1)
    result=torch.stack((first[:,:,:,0],first[:,:,:,1:].mean(3),high[:,:,:,0],high[:,:,:,1:].mean(3)),dim=-1)
    return to_numpy(result.contiguous(),np.float32)


def evidence(t,phy,bank):
    # First two indices of bank are query and class. Four separate seed spaces, four kernels.
    margin=timeline.lower(t)
    base=field.features(margin,phy.mean(2))[1]
    def norm(z):
        return (z-z.mean(1,keepdims=True))/np.sqrt(z.var(1,keepdims=True)+1.e-7)
    z=norm(margin)
    i=np.arange(len(z))
    match=z.argmax(1)
    def summary(x):
        a=norm(x)
        q=logsumexp(z[:,:,None]+a,axis=1)-logsumexp(z,axis=1)[:,None]-logsumexp(a,axis=1)+np.log(z.shape[1])
        return np.column_stack((q,a[i,match],a.max(1),(z[:,:,None]*a).mean(1),x[i,match]))
    features=bank.mean(2,dtype=float)
    mean=features.mean(2)
    uncertainty=norm(features).std(2,ddof=1)
    first=summary(features[:,:,0,:])
    avg=summary(mean[:,:,:2])
    diverse=summary(-uncertainty)
    phase=summary(mean[:,:,2:])
    # The unique contribution of other training runs is measured relative to seed one.
    one=np.column_stack((base,first))
    return (base,one,np.column_stack((one,avg,diverse,phase)),np.column_stack((one,avg)),
            np.column_stack((one,diverse)),np.column_stack((one,phase)))


def shrink(x,y,ids):
    # Honest omitted-identity calibration of the *readout*. The similarity models are frozen.
    prob=np.empty((len(y),2))
    for tx in np.unique(ids//20):
        keep=ids//20!=tx
        for j,features in enumerate(x):
            w=train(features[keep],y[keep])
            prob[~keep,j]=expit(apply(features[~keep],w))
    d=prob[:,1]-prob[:,0]
    residual=y.astype(float)-prob[:,0]
    def group(v):
        return np.array([v[ids%20//10==k].mean() for k in (0,1)])
    a,b=group(d*d),group(d*residual)
    alpha=risk.worst_risk(a,b)
    return alpha,dict(alpha=alpha,brier_single=group(residual**2).tolist(),
                      brier_augmented=group((residual-d)**2).tolist(),
                      brier_held=group((residual-d*alpha)**2).tolist())


def learn(signals,physical,raw):
    n=raw.shape[1]
    require(len(signals)==20*n and raw.shape==(n*20,n,3,2),'Mismatched calibration gallery')
    feats=[]
    masks=[]
    ids=[]
    gram=similarities(signals,signals)
    g=field.similarity(physical,physical)
    for b in range(4):
        held=np.tile(BLOCKS==b,n)
        rows=np.flatnonzero(held)
        y=rows//20
        h=gram[held][:,~held].reshape(-1,n,15,4,4)
        v=g[held][:,~held].reshape(-1,n,15,6)
        t=raw[held].sum(3)
        other=(y+1+np.arange(len(y))%(n-1))%n
        for j,remove in enumerate((other,y)):
            feats.append(evidence(omit(t,remove),omit(v,remove),omit(h,remove)))
            masks.append(np.full(len(y),j==0))
            ids.append(rows)
    rows=tuple(np.concatenate(z) for z in zip(*feats,strict=True))
    mask=np.concatenate(masks)
    alpha,stats=shrink(rows[1:3],mask,np.concatenate(ids))
    return tuple(train(x,mask) for x in rows),alpha,stats

def estimate(ref,phys,weights,q,v,table):
    n=table.shape[1]
    gram=similarities(q,ref).reshape(len(q),n,20,4,4)
    g=field.similarity(v,phys).reshape(len(q),n,20,6)
    pred=[]
    for b in range(4):
        z=evidence(np.delete(table.sum(3),b,axis=2),g[:,:,BLOCKS!=b],gram[:,:,BLOCKS!=b])
        pred.append(np.column_stack([expit(apply(x,w)) for x,w in zip(z,weights,strict=True)]))
    return np.mean(pred,axis=0)


def action(alpha,prob,old,anchor,base):
    none,one,all_four,means,scatter,phase=prob.T
    shift=2.*alpha*(all_four-one)
    result=np.column_stack((old+shift,old+2.*(all_four-one),old+2.*(means-one),
             old+2.*(scatter-one),old+2.*(phase-one),old+2.*(one-none),
             old+2.*(all_four-none),old,base,anchor+shift))
    require(result.shape==(len(prob),len(ARMS)) and np.isfinite(result).all(),'Invalid multi-model result')
    return result


def register(c,root,out,states,cal,reader):
    waves=[]
    responses=[]
    models=[]
    prev=0
    for (state,row),(n,sid,_,_,_,x) in zip(states,support(root.parent,c),strict=True):
        t=perf_counter()
        waves.append(x)
        delta=reader.read(x)
        responses.append(delta)
        bank=np.concatenate(responses)
        phy=field.measure(np.concatenate(waves))
        raw,_=oob.merge(cal,n,sid,state.ids,prev)
        weights,alpha,stats=learn(bank,phy,raw)
        file=out/f'multi-{n}.npz'
        # Only the approved delta, previous calls retain their own registration data.
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,delta=delta,
                     seeds=SEEDS,alpha=alpha,**{f'w{i}':w for i,w in enumerate(weights)})
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names and tuple(f['seeds'])==SEEDS,'Wrong committee state')
            responses[-1]=f['delta']
            models.append((np.concatenate(responses),phy,tuple(f[f'w{i}'] for i in range(6)),float(f['alpha'])))
        row['detector_bytes']+=sum((out/f"multi-{len(m[0])//20}.npz").stat().st_size for m in models)
        row.update(fit_s=perf_counter()-t,**stats)
        print('AGREEMENT_FROZEN',n,alpha,row['fit_s'],flush=True)
        prev=n
    return models


def run(path,config):
    import torch
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_committee' and
            c['policy_run']==POLICY[panel(c)==FIRST],'Wrong consensus data')
    d,paths=timeline.frozen(root,c)
    cal,field_root=load_inputs(root,c)
    prior=root.parent/c['policy_run']/'osr'
    meta=read(prior/'complete.json')
    require(meta['primary']==risk.PRIMARY and meta['base']==field_root.parent.name
            and meta['upstream']==panel(c) and meta['space']==POSITION,'Wrong prior verifier')
    reader=Encoders(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=register(c,root,out,states,cal,reader)
    print('ALL_AGREEMENT_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet metadata')
        keys,x=f['ids'],f['iq']
    t=perf_counter()
    v=field.measure(x)
    signals=reader.read(x)
    prep=perf_counter()-t
    with (out/'blind_consensus.npz').open('xb') as f:
        np.savez(f,ids=keys,signals=signals,seeds=SEEDS,version=VERSION)
    t=perf_counter()
    one=reader.read(x[:1])
    b1=perf_counter()-t
    for info,(ref,phys,weights,alpha) in zip(timeline.inputs(root,c,states,d,paths),models,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,ids) and np.array_equal(ids,f['ids']) and tuple(f['names'])==state.names
                    and tuple(f['support_ids'])==state.ids and str(f['sid'])==row['sid']
                    and np.array_equal(f['pred'],p) and np.array_equal(f['anchor'],a)
                    and tuple(f['arms'])==risk.ARMS,'Changed name, observation or score')
            old,anchor,base=(f['scores'][:,risk.ARMS.index(k)] for k in (risk.PRIMARY,'anchor_lr','field'))
        t=perf_counter()
        single=estimate(ref,phys,weights,one,field.measure(x[:1]),table[:1])
        mid=perf_counter()
        data=[]
        for j in range(0,len(x),64):
            ix=slice(j,j+64)
            data.append(estimate(ref,phys,weights,signals[ix],tuple(q[ix] for q in v),table[ix]))
        values=np.concatenate(data)
        require(np.allclose(single,values[:1],atol=2.e-4,rtol=2.e-4),'Non-local multi-network decision')
        result=action(alpha,values,old,anchor,base)
        row.update(B1_detector_s=mid-t+b1,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=state.names,ids=ids,support_ids=state.ids,sid=row['sid'],arms=ARMS,
                     pred=p,anchor=a,scores=result,estimates=values)
        print('CONSENSUS_DECISIONS',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(keys),
          stages=[r for _,r in states],upstream=panel(c),base=c['policy_run'],encoder_cost=reader.sizes,
          preparation_s=prep,peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
