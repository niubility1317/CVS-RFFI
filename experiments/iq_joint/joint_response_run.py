"""Measure joint corrections of individual source packets with the side-local frozen PAMF."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import paired_ranking_run as hard
import step_response_run as native
import relative_action_run as upstream
import joint_response as m
from joint_response import ARMS,Recovery,first,group,config,choose
from risk_field_run import clip_folds
from sample_field_run import paired_order
from frozen_guide_run import FrozenStudy
from fingerprint_preserve import FrozenReadout,margin
from fit import policy,export
from motion_field_run import predict_group

RUN="20261218-phase1-iq-joint-response-wisig-lora-m64-r120"
SEED=2026123129
DRAW=2026123128
SHARDS=4
EPOCHS=16
STEPS=2400
FIELDS=("total","from_srk","from_sir","gap","feature","noise_effect","paired")
evaluate=partial(native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=native.metadata(side,"SIR0")
    for k in ("identity","counterfactual","swap","base_bank"):
        del spec[k]
    paths=[(b.RUNS/run/side/k/"final.pt").as_posix() for run,k in
           ((native.RUN,"SIR0"),(hard.RUN,"PRR8"))]
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,draw_seed=DRAW,packets=600,sources=[spec["parent"],*paths],
                bank=(b.RUNS/RUN/side).as_posix(),epochs=EPOCHS,steps=STEPS,
                updates=STEPS if key==first(key) else 0,**config(key))


def fresh(groups,mates,nl):
    free,occupied=upstream.unoccupied(groups,mates,nl)
    previous=upstream.fresh(groups,mates,nl).ravel()
    free[previous]=False
    free[mates[previous]]=False
    rng=np.random.default_rng(DRAW)
    ids=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),120,replace=False).reshape(SHARDS,30)
                  for g in np.unique(groups)],1)
    used=np.r_[occupied,previous]
    if (ids.shape!=(SHARDS,5,30) or np.any(ids<nl) or len(np.unique(ids))!=600 or
            np.intersect1d(ids,np.r_[used,mates[used]]).size or np.any(ids>=mates[ids])):
        raise ValueError("New generator sources overlap a parent or its mate")
    return ids


def assemble(side,key):
    load=native.fixed.old.frozen
    natural=load(side,native,"SIR0",m.local.Recovery)
    replay=load(side,hard,"PRR8",hard.Recovery)
    same=natural.parent.state_dict()
    other=replay.parent.state_dict()
    if same.keys()!=other.keys() or any(not torch.equal(v,other[k]) for k,v in same.items()):
        raise ValueError("Incompatible waveform parents")
    model=Recovery(key,b.N[side])
    model.parent=natural.parent
    model.natural=natural.head
    model.hard=replay.head
    return model.eval().requires_grad_(False)


def effects(reader,exact,clean,signals):
    idx=torch.arange(len(signals),device=signals.device).repeat_interleave(m.N)
    y=clean[0].argmax(1)
    rows=[]
    for waves,g in zip(signals.flatten(0,1).split(96),idx.split(96),strict=True):
        logits,_,h,_,_=reader(exact(waves))
        hit=(logits.argmax(1)==y[g]).float()
        sim=F.cosine_similarity(h,clean[2][g],dim=3).mean(1)
        rows.append(torch.cat((hit[:,None],margin(logits,y[g])[:,None],sim),1))
    return torch.cat(rows).reshape(len(signals),m.N,9)


@torch.no_grad()
def prepare(side,index,smoke=False):
    model=assemble(side,ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    records=[]
    n=0
    for x,y,s,info,_ in upstream.pool.source_batches(side,index,sampler=fresh,draw=DRAW):
        if int(info[0,2])==0:
            clean=reader(exact(x))
        z,(atoms,w,control),ctx=model.prepare(y)
        actual=m.render(z,atoms,w)
        obs=effects(reader,exact,clean,actual)
        quiet=m.local.nd.transplant(s,z)[0][:,m.local.BASIS:]-z[:,None]
        # Freeze the observed base, grid indices and coefficients when removing added noise.
        stable=effects(reader,exact,clean,m.render(z,quiet,w))[:,:,:2].contiguous()
        if not all(q.isfinite().all() for q in (obs,stable,ctx)):
            raise FloatingPointError("Nonfinite fused source effect")
        if smoke:
            reader.close()
            orig=m.local.Recovery("SIR1",b.N[side])
            orig.parent=model.parent
            orig.head=model.natural
            restored=actual[torch.arange(len(y),device=y.device),control]
            torch.testing.assert_close(restored,orig(y),atol=.0001,rtol=.0001)
            for k in group(ARMS[0]):
                model.key=k
                with torch.inference_mode():
                    torch.testing.assert_close(model(y[:1]),model(y)[:1],atol=.001,rtol=.001)
            results,_=evaluate(model,group(ARMS[0]),y,ref,exact,side)
            if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
                raise ValueError("Incomplete joint prediction")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        records.append([v.cpu() for v in (ctx,obs,info,stable,control)])
        n+=len(x)
        if n==len(x) or n%750==0:
            print("FUSED_ACTIONS",side,index,n,flush=True)
    reader.close()
    guard.end_reader(ref)
    if n!=3750:
        raise ValueError("Incomplete measurement shard")
    data=[torch.cat(seq) for seq in zip(*records,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def coverage(side,info):
    ids,rx,code,scene=info.unbind(1)
    if (len(info)!=15000 or len(ids.unique())!=600 or ids.min()<b.ROLES[side][0] or
            code.min()<0 or code.max()>24 or len((ids*25+code).unique())!=15000 or
            torch.bincount(rx).tolist()!=[3000]*5 or
            torch.bincount(scene+1).tolist()!=[600*q for q in (1,3,3,5,3,3,7)]):
        raise ValueError("Wrong physical cohort or perturbation counts")
    return dict(U=dict(packets=600,corrupt=14400*EPOCHS,clean=600*EPOCHS,unique=14400,
                       min_views=24,scenes=[600*q*EPOCHS for q in (3,3,5,3,3,7)],
                       new_unique=3600,noise_twins=3600*EPOCHS))


def bank(side):
    shards=[]
    for i in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong source or references")
        shards.append(q["data"])
    data=[torch.cat(t) for t in zip(*shards,strict=True)]
    return data,coverage(side,data[2])


def fit(side,key):
    data,counts=bank(side)
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=m.Surface().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for _ in range(EPOCHS):
        total=0.
        for ix in paired_order(data[2],gen):
            x,obs,info,stable,ctrl=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            loss,stats=m.objective(net(x),obs,stable,ctrl,info[:,1],config(key))
            if not stats.isfinite().all():
                raise FloatingPointError("Nonfinite joint loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=stats
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,key,step,stats.tolist(),round(time.monotonic()-start,2),flush=True)
        hist.append((total/150).tolist())
    if step!=STEPS:
        raise ValueError("Incomplete joint fitting")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=assemble(side,key)
    model.head=net.cpu()
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==key else 0,seconds=secs if k==key else 0.))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=native.stats,
                      held_evaluator=partial(native.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
