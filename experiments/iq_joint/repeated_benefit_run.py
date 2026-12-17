"""Matched benefit experiment: breadth, pooling, and repeated response."""
import sys
import time
import numpy as np
import torch

import bindings as b
from action_surface_run import RUN as ORIGINAL, DRAW_SEED, prepare, STEPS
from repeated_benefit import ARMS, design, make_head, pair_index, supervision, loss_fn, RepeatedInverse
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from measure_run import predict_native
from packet_metric_run import RUN as PARENT, subset
from risk_field_run import draw_ids,clip_folds
from supported_repair_run import SEED, metadata as parent_meta


RUN="20261217-phase1-iq-repeated-benefit-wisig-lora-m22-r71"
SHARDS=8
EXTRA=2026122007


def extra_ids(groups,mates,nl,seed):
    original=draw_ids(groups,mates,nl,DRAW_SEED).ravel()
    taken=np.concatenate((original,subset(nl,len(groups))))
    free=np.arange(len(groups))<mates
    free[taken]=False
    free[mates[taken]]=False
    rng=np.random.default_rng(seed)
    rows=[]
    for g in np.unique(groups):
        ok=(groups==g)&free
        if (groups[mates[ok]]!=g).any():
            raise ValueError("Unexpected cross receiver")
        left=rng.choice(np.flatnonzero(ok[:nl]),80,replace=False)
        right=nl+rng.choice(np.flatnonzero(ok[nl:]),240,replace=False)
        rows.append(np.concatenate((left.reshape(SHARDS,-1),right.reshape(SHARDS,-1)),axis=1))
    return np.stack(rows,1)


def metadata(side,key):
    large,attention,label=design(key)
    p=parent_meta(side,"PV1")
    del p["rule"]
    return dict(p,stage=key,expanded=large,attention=attention,label=label,
                extra_seed=EXTRA if large else None,epochs=2 if large else 6)


def quota(side,info,large):
    n=2400 if large else 800
    epochs=2 if large else 6
    ids,rx,_,scene=info.unbind(1)
    if not torch.equal(torch.bincount(rx),torch.full((5,),n*5,dtype=torch.long)):
        raise ValueError("Unbalanced source receiver counts")
    result={}
    for role,keep,count in (("L",ids<b.ROLES[side][0],n//4),("U",ids>=b.ROLES[side][0],3*n//4)):
        if len(ids[keep].unique())!=count or len(ids[keep])!=25*count:
            raise ValueError("Wrong source coverage")
        per=torch.bincount(scene[keep]+1,minlength=7).tolist()
        if per!=[t*count for t in (1,3,3,5,3,3,7)]:
            raise ValueError("Unequal environment queues")
        result[role]=dict(packets=count,unique=sum(per[1:]),min_views=24,
                    corrupt=sum(per[1:])*epochs,clean=per[0]*epochs,
                    scenes=[v*epochs for v in per[1:]],new_unique=count*6,noise_twins=count*6*epochs)
    return result


def bank(side,meta):
    if b.source_parent(side).as_posix()!=meta["source"]:
        raise ValueError("Different source bank")
    rows=[]
    locations=[(ORIGINAL,4,DRAW_SEED)]
    if meta["expanded"]:
        locations.append((RUN,SHARDS,EXTRA))
    for run_id,count,seed in locations:
        for i in range(count):
            d=torch.load(b.RUNS/run_id/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
            if (d["side"],d["source"],d["seed"],d["parent"],d["index"])!=(
                side,meta["source"],seed,meta["parent"],i):
                raise ValueError("Mismatched source shard")
            rows.append([d["data"][j] for j in (0,2,3,6)])
    features,whole,identity,info=[torch.cat(q) for q in zip(*rows,strict=True)]
    pairs=pair_index(info)
    counts=quota(side,info,meta["expanded"])
    return (features.cuda(),whole.cuda(),identity.cuda(),pairs.cuda(),info[:,1].cuda(),counts)


def smoke(side):
    key="DR5"
    meta=metadata(side,key)
    x,w,t,pair,rx,_=bank(side,meta)
    gain,active,_=supervision(w,t,pair,meta["label"])
    net=RepeatedInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT)).cuda()
    ix=torch.cat([(rx==j).nonzero().flatten()[:20] for j in range(5)])
    loss=loss_fn(net.value(x[ix]),gain[ix],active[ix],rx[ix])
    loss.backward()
    if not loss.isfinite() or clip_folds(net.value).min()<=0:
        raise ValueError("Invalid held-fold gradient")
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    from refine_run import training_bank
    obs=b.tensor(training_bank(side,b.source_parent(side))[:4,1])
    with torch.no_grad():
        y=net.eval()(obs)
        pred,_=b.forward(ref,exact(y),side)
        if not pred.isfinite().all() or pred.shape!=(len(obs),b.CLASSES[side]):
            raise ValueError("Bad readout")
        torch.testing.assert_close(y[:1],net(obs[:1]),rtol=2.e-4,atol=5.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


@torch.no_grad()
def held(net,x,rx,active,identity,wave):
    reports=[]
    for j in range(5):
        rows=[]
        for ix in (rx==j).nonzero().flatten().split(100):
            pos,neg,admit=net(x[ix])
            value=(pos[j]-neg[j]).squeeze(1)
            score=torch.cat((torch.zeros_like(value[:,:1]),value),1)
            action=score.argmax(1,True)
            prob=admit[j,:,0]
            target=active[ix,0]
            delta=identity[ix,0,:1]-identity[ix,0].gather(1,action)
            wave_delta=wave[ix,0,:1]-wave[ix,0].gather(1,action)
            rows.append(torch.cat((target,prob.sigmoid(),delta,wave_delta),1))
        a,p,i,w=torch.cat(rows).unbind(1)
        reports.append(dict(fold=j,n=len(a),actual=float(a.mean()),predicted=float(p.mean()),
                        brier=float((a-p).square().mean()),positive=float((i>.05).float().mean()),
                        negative=float((i<-.05).float().mean()),id_gain=float(i.mean()),wave_gain=float(w.mean())))
    return reports


def fit_head(net,x,gain,active,rx,epochs,side,key):
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    groups=[(rx==j).nonzero().flatten() for j in range(5)]
    step=0
    start=time.monotonic()
    for epoch in range(epochs):
        order=torch.stack([g[torch.randperm(len(g),device="cuda")] for g in groups],1)
        for batch in order.split(20):
            step+=1
            ix=batch.flatten()
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(x[ix]),gain[ix],active[ix],rx[ix])
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            if step in (1,10,STEPS) or step%200==0:
                print("FIT",side,key,step,STEPS,float(loss),round(time.monotonic()-start,1),
                      "epoch",epoch+1,flush=True)
    if step!=STEPS:
        raise ValueError("Unexpected budget")
    elapsed=time.monotonic()-start
    return elapsed


def train(side,key,out):
    meta=metadata(side,key)
    x,w,t,pair,rx,counts=bank(side,meta)
    gain,active,_=supervision(w,t,pair,meta["label"])
    torch.manual_seed(SEED)
    net=make_head(key).cuda()
    elapsed=fit_head(net,x,gain,active,rx,meta["epochs"],side,key)
    admitted=held(net.eval(),x,rx,active,t,w)
    model=RepeatedInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT))
    model.value.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,admitted=admitted,params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
           seconds=elapsed))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]),run_id=RUN,select=extra_ids,draw_seed=EXTRA)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Mismatched repeated response metadata")
        m=load(out/"final.pt",RepeatedInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,m)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Invalid stage or truth side")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
