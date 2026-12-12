"""Test blocked vs receiver-balanced IQ gates and cross the temporal/spectral training losses."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_split_peer_repeat as repeat


weak,q,base = repeat.weak,repeat.q,repeat.base
SEED = 2026121973
TAG = "PAWR_BALANCED_PEER"
READOUTS = ("original","blocked","balanced","vote")
ARMS = ("both_paired","temporal_weak","spectral_weak","both_weak")
RATES = ("0.2","0.5")
PEER = weak.MODES.index("peer")


def folds(groups):
    """Keep simulator and banks unchanged. Partition physical rows within each collection."""
    groups = np.asarray(groups)
    labels,counts = np.unique(groups,return_counts=True)
    if len(groups)!=1200 or len(labels) not in (5,15) or not np.all(counts==1200//len(labels)):
        raise ValueError("Expected a balanced 1200-packet gate bank")
    rng = np.random.default_rng(SEED)
    parts = [rng.permutation(np.flatnonzero(groups==key)).reshape(5,-1) for key in labels]
    panels = np.concatenate(parts,axis=1)
    if len(np.unique(panels))!=1200 or panels.shape!=(5,240):
        raise ValueError("Cross-validation folds lost physical records")
    # Use the relative original order after choosing held IDs to isolate membership.
    orders = [np.arange(1200)]
    for held in panels:
        orders.append(np.concatenate((np.setdiff1d(np.arange(1200),held),np.sort(held))))
    stats=[]
    for j,order in enumerate(orders):
        row = [[int((groups[ix]==k).sum()) for k in labels] for ix in (order[:960],order[960:])]
        if j and not all(min(a)==max(a) for a in row):
            raise ValueError("Receiver balance failed")
        stats.append(row)
    return orders,stats


def reorder(cache,idx):
    if any(len(v)!=3600 for v in cache):
        raise ValueError("Expected three views of the same 1200 physical rows")
    take = torch.as_tensor(idx,dtype=torch.long)
    return tuple(z.unflatten(0,(3,1200)).index_select(1,take).flatten(0,1) for z in cache)


def fit_gates(side,data,orders):
    nets,events = [],[]
    for j,ix in enumerate(orders):
        # Initialize and sample minibatch positions identically across the six gates.
        torch.manual_seed(SEED+1)
        net,mu,sd,cut,event = weak.fit_utility(side,reorder(data,ix))
        nets.append((net,mu,sd,cut[:,PEER]))
        events.append(event)
        print(TAG+"_GATE",side,j,event,cut[:,PEER].tolist(),flush=True)
    return nets,events


def admit(f,valid,gates):
    votes = []
    for net,mu,sd,cut in gates:
        score = weak.scores(net(((f-mu)/sd).clamp(-8.,8.)))[:,PEER]
        if not bool(score.isfinite().all()):
            raise ValueError("Nonfinite gate score")
        votes.append((score[:,None]>=cut[None])&valid[:,None])
    if len(votes)!=7:
        raise ValueError("Need the legacy, blocked and five balanced gates")
    return torch.stack((votes[0],votes[1],votes[2],torch.stack(votes[2:]).sum(0)>=3),1)


@torch.no_grad()
def factorial(y,stack,*,return_bases=False,return_context=False):
    paths,timer,parent,models = stack
    raw,mid,t,lag = weak.stages(paths,timer,y)
    idx = q.study.parent_index(y,raw,mid,parent)
    ref = raw[torch.arange(len(y),device=y.device),idx]
    fields,_ = weak.from_stages(models,t)
    menu = weak.proposals(ref,fields)
    w,ok,u = weak.render(y,ref,menu,t[:,(2,4)])
    f = weak.features(y,ref,raw,mid,w,u,ok)
    # Apply the same out-of-fold frame sharing to each branch's separate control.
    plain = torch.stack([weak.peer_field(ref,z) for z in fields[:,0].unbind(1)],1)
    reg = menu[:,PEER]
    only_d = torch.stack((reg[:,0],plain[:,1]),1)
    only_g = torch.stack((plain[:,0],reg[:,1]),1)
    # First four slots all have the same 0.6% dose by construction.
    choices = torch.stack((plain,only_d,only_g,reg,reg),1)
    if tuple(weak.DOSES[:4])!=(.006,)*4:
        raise ValueError("Factorial slots no longer have the same dose")
    waves,support,_ = weak.render(y,ref,choices,t[:,(2,4)])
    waves,support = waves[:,:4],support[:,:4]
    torch.testing.assert_close(waves[:,3],w[:,PEER],rtol=2e-5,atol=3e-6)
    # Analyze the original policy on all valid packets. For waveform comparisons,
    # require every arm to implement the same valid windows.
    same = (support==support[:,3:4]).flatten(1).all(1)
    result = raw,ref,idx,waves,f,ok[:,PEER].any(1),same
    if return_context:
        return result,(t,mid,fields)
    return (*result,t[:,(2,4)]) if return_bases else result


def statistics(h,idx,adopt,same,side):
    # h is [B, raw D, raw G, fixed PAWR, learned reference, 4x(5 actions), 2 full removals].
    d0,g0,pawr,ref = h[:,:4].unbind(1)
    native=d0 if side=="wisig" else g0
    arms=h[:,4:-2].unflatten(1,(4,5))
    d0_on,g0_on=h[:,-2:].unbind(1)
    old=arms[:,3,0]
    active = {}
    for k,rate in enumerate(RATES):
        schedule = {}
        standard = torch.where(adopt[:,0,k],old,ref)
        for j,gate in enumerate(READOUTS):
            mask=adopt[:,j,k]
            main,d,g,dm,gm=torch.where(mask[:,None],arms[:,3],ref[:,None]).unbind(1)
            schedule[gate]=dict(writes=int(mask.sum()),count=int(main.sum()),
                native=weak.compare(main,native),pawr=weak.compare(main,pawr),vs_original=weak.compare(main,standard),
                natural=[weak.compare(main,g),weak.compare(main,d)],matched=[weak.compare(main,gm),weak.compare(main,dm)],
                whole=[weak.compare(main,torch.where(mask,g0_on,g0)),weak.compare(main,torch.where(mask,d0_on,d0))],
                exclusive=int((main&~ref&~dm&~gm).sum()))
        active[rate]=schedule
    fact={}
    for j,key in enumerate(("original","vote")):
        mask=adopt[:,READOUTS.index(key),1]&same
        readout=torch.where(mask[:,None,None],arms,ref[:,None,None])
        both=readout[:,3,0]
        stats={}
        for name,w in zip(ARMS,readout.unbind(1),strict=True):
            main,d,g,dm,gm=w.unbind(1)
            stats[name]=dict(count=int(main.sum()),native=weak.compare(main,native),pawr=weak.compare(main,pawr),
                vs_both=weak.compare(main,both),natural=[weak.compare(main,g),weak.compare(main,d)],
                matched=[weak.compare(main,gm),weak.compare(main,dm)],exclusive=int((main&~ref&~dm&~gm).sum()))
        fact[key]=dict(writes=int(mask.sum()),rows=stats,
                       extra_temporal=weak.compare(both,readout[:,2,0]),extra_spectral=weak.compare(both,readout[:,1,0]))
    return dict(rows=len(h),native=int(native.sum()),pawr=int(pawr.sum()),reference=int(ref.sum()),
        reference_usage=torch.bincount(idx,minlength=2).tolist(),schedules=active,factorial=fact,matched=int(same.sum()))


@torch.no_grad()
def held(project,side,bank,rows,stack,gates,reader,batch,control):
    clean = bank["clean"][rows.tolist()]
    teacher = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    panels=[]
    for v,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            raw,ref,idx,w,f,ok,same=factorial(y,stack)
            mask=admit(f,ok,gates)
            fixed=q.compact.forward(*control,y)
            waves=torch.cat((raw,fixed[:,None],ref[:,None],w[:,:,:5].flatten(1,2),w[:,3,5:]),1)
            logits=q.study.classified(reader,waves,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit=logits.argmax(2)==teacher[i:i+len(y),None]
            parts.append(tuple(x.cpu() for x in (hit,idx,mask,same)))
        panels.append(statistics(*base.parent.pack_cache(parts),side))
        print(TAG+"_HELD",side,v,len(rows),panels[-1]['native'],panels[-1]['pawr'],flush=True)
    return panels


@torch.no_grad()
def smoke(side,stack,legacy):
    weak.smoke(side,*stack[:3])
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    a,ref,idx,w,f,ok,same=factorial(y,stack)
    orig=repeat.observations(y,stack,legacy)
    torch.testing.assert_close(orig[3],w[:,3],rtol=2e-5,atol=3e-6)
    torch.testing.assert_close(orig[2],idx)
    mask=admit(f,ok,[legacy]*7)
    torch.testing.assert_close(mask[:,0],orig[5][:,(1,0)])
    torch.testing.assert_close(mask[:,0],mask[:,-1])
    print(TAG+"_CONTROL_PASS",side,flush=True)


def run(project,side,out):
    start=time.perf_counter()
    stack,legacy=repeat.load(project,side)
    torch.manual_seed(SEED)
    smoke(side,stack,legacy)
    _,_,bank,fit,groups=weak.roles(project,side)
    orders,stats=folds(bank["source_group_rows"][fit])
    print(TAG+"_GROUPS",side,stats[0],stats[1],flush=True)
    reader=q.dual.identity.reader(project,side)
    batch=40 if side=="wisig" else 8
    data=weak.calibration_data(project,side,bank,fit,stack,reader,batch)
    gates,events=fit_gates(side,data,orders)
    del data
    q.compact.save(out/"balance.pt",dict(side=side,parent=repeat.PARENT,seed=SEED,folds=stats,rates=weak.RATES,
        gates=[(net.state_dict(),mu,sd,cut) for net,mu,sd,cut in gates],steps=weak.RANK_STEPS))
    print(TAG+"_FROZEN",side,flush=True)
    control=q.compact.teacher(project,side)
    all_gates=[legacy,*gates]
    result=[held(project,side,h,r,stack,all_gates,reader,batch,control) for h,r in groups]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=repeat.PARENT,gate_fit=960,calibrate=240,events=events,
        assignments=stats,hold=[len(r) for h,r in groups],rates=RATES,arms=ARMS,readouts=READOUTS,panels=result,
        thresholds=[g[3].tolist() for g in all_gates],elapsed_seconds=time.perf_counter()-start,
        claim="Same exposed 1943 cohorts, frozen paired and transfer variants, source-U gate only."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if (out/"balance.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Existing balanced run")
    run(args.project,args.side,out)
