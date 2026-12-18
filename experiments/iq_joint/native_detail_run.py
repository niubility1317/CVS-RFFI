"""Source-only intervention bank for recovering details from the observed waveform."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import common_repair_run as old
from native_detail import (ARMS,START,N,REGIONS,Estimator,Recovery,config,first,group,choose,
                           physical_targets,local_features,transplant,waveform,objective)
from risk_field_run import clip_folds
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from fit import policy,export
from motion_field_run import predict_group
from predict import decide
from noise_response import energy

RUN="20261218-phase1-iq-native-detail-wisig-lora-m48-r114"
SHARDS=4
SEED=2026123125
UPDATES=2400
FIELDS=("total","event","margin","feature","raw_role","noise","paired")


def metadata(side,key):
    m=old.metadata(side,old.ARMS[0])
    for name in ("strata","joint","sequence","simulate","twins","swap","rule"):
        del m[name]
    return dict(m,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,bank=(b.RUNS/RUN/side).as_posix(),**config(key),
                updates=UPDATES if key==first(key) else 0)


def assemble(side,key):
    net=Recovery(key,b.N[side])
    net.parent=old.frozen(side,old.prior.signed,"SRK1",old.risk.Recovery)
    return net.eval().requires_grad_(False)


def effects(reader,exact,clean,z,waves):
    label=clean[0].argmax(1)
    width=waves.size(1)+1
    ids=torch.arange(len(z),device=z.device).repeat_interleave(width)
    values=[]
    choices=torch.cat((z[:,None],waves),1).flatten(0,1)
    for q,ix in zip(choices.split(96),ids.split(96),strict=True):
        logits,_,features,_,_=reader(exact(q))
        hit=(logits.argmax(1)==label[ix]).float()
        similarity=F.cosine_similarity(features[:,:,:2],clean[2][ix,:,:2],dim=3).mean(1)
        values.append(torch.cat((hit[:,None],margin(logits,label[ix])[:,None],similarity),1))
    return torch.cat(values).reshape(len(z),width,4)


@torch.no_grad()
def prepare(side,index,smoke=False):
    net=assemble(side,ARMS[0])
    left=old.frozen(side,old.value,"AVP14",old.av.Recovery)
    old.prior.prev.confirm(net.parent.library,left.library)
    left.library=net.parent.library
    net.cuda()
    left.cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    batches=[]
    n=0
    for x,y,s,info,_ in old.prior.pool.source_batches(side,index,sampler=old.prior.fresh,draw=old.prior.DRAW):
        if int(info[0,2])==0:
            clean=reader(exact(x))
        a,z=old.anchors(net.parent,left.head,y)
        waves,coherence=transplant(y,z)
        features=local_features(y,z,waves,coherence)
        iq=waveform(net.parent.library.dsp,y,z)
        t=effects(reader,exact,clean,z,waves)
        av_ok=reader(exact(a))[0].argmax(1)==clean[0].argmax(1)
        data=[features,t,info,iq,physical_targets(y,s),av_ok]
        if not all(v.isfinite().all() for v in data):
            raise FloatingPointError("Nonfinite intervention record")
        if smoke:
            torch.testing.assert_close(a,left(y),atol=.0007,rtol=.0007)
            torch.testing.assert_close(z,net.parent(y),atol=.0007,rtol=.0007)
            torch.testing.assert_close(waves[:,0],y,atol=0,rtol=0)
            parts=net.proposals(y)
            for key in group(ARMS[0]):
                net.key=key
                out=choose(key,*parts)[0]
                with torch.inference_mode():
                    torch.testing.assert_close(net(y[:1]),out[:1],atol=.001,rtol=.001)
                if not reader(exact(out))[0].isfinite().all():
                    raise ValueError("Bad native output")
            records,_=evaluate(net,group(ARMS[0]),y,ref,exact,side)
            if len(records)!=6 or any(q.shape!=(len(y),3) for q in records):
                raise ValueError("Broken prediction output")
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        batches.append([v.cpu() for v in data])
        n+=len(x)
        if n==len(x) or n%1000==0:
            print("DETAIL_BANK",side,index,n,flush=True)
    reader.close()
    guard.end_reader(ref)
    if n!=10000:
        raise ValueError("Incomplete source draw")
    data=[torch.cat(v) for v in zip(*batches,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def source_counts(banks):
    info=torch.cat([d[2] for d in banks])
    hit=torch.cat([d[1][...,0] for d in banks]).bool()
    avp=torch.cat([d[5] for d in banks])
    prior,raw=hit[:,0],hit[:,1]
    both=~prior&~avp
    neither=both&~raw
    local=hit[:,1+START:]
    flags=dict(raw_kept=both&raw,common=both,common_correct=prior&avp,
               lost_from_raw=raw&~prior,improved_over_raw=prior&~raw,
               neither=neither,whole=neither&hit[:,2:1+START].any(1),
               local=neither&local.any(1),time=neither&local[:,:REGIONS].any(1),
               band=neither&local[:,REGIONS:].any(1),
               local_unique=neither&local.any(1)&~hit[:,2:1+START].any(1))
    return {str(i):dict(n=int((info[:,3]==i).sum()),
                  **{k:int((v&(info[:,3]==i)).sum()) for k,v in flags.items()}) for i in range(-1,6)}


def bank(side):
    banks=[]
    for i in range(SHARDS):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong packet bank or parent")
        banks.append(q["data"])
    counts=old.prior.pool.coverage(side,torch.cat([d[2] for d in banks]))
    counts["detail"]=source_counts(banks)
    return banks,counts


def step(net,data,ix,cfg):
    x,t,info,iq,noise=[v.index_select(0,ix).cuda() for v in data[:5]]
    loss,stats=objective(net(x,iq),t,info[:,1],noise,cfg)
    if not stats.isfinite().all():
        raise FloatingPointError("Invalid source loss")
    loss.backward()
    clip_folds(net)
    return stats


def optimize(banks,side,key,cfg,*,factory=Estimator,update=step,seed=SEED):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=factory().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    n=0
    for _ in range(6):
        total=0.
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[j]
            for ix in old.training.paired_order(data[2],gen):
                opt.zero_grad(set_to_none=True)
                vals=update(net,data,ix,cfg)
                opt.step()
                sched.step()
                total+=vals
                n+=1
                if n in (1,10) or n%200==0:
                    print("FIT",side,key,n,vals.tolist(),round(time.monotonic()-start,2),flush=True)
        hist.append((total/400).tolist())
    if n!=UPDATES:
        raise ValueError("Incomplete source fit")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    return net,hist,secs,peak


def fit(side,key):
    banks,counts=bank(side)
    net,hist,secs,peak=optimize(banks,side,key,config(key))
    model=assemble(side,key)
    model.head=net.cpu()
    for rule in group(key):
        dest=b.RUNS/RUN/side/rule
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,rule),history=hist,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               peak_MiB=peak if rule==key else 0,seconds=secs if rule==key else 0.))
        print("FROZEN",side,rule,flush=True)


@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side,*,selector=choose):
    z,waves,scores=net.proposals(y)
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite scores")
    raw=decide(ref,exact(y),side)
    cache=[]
    results=[]
    audit=[]
    for key in keys:
        out,w=selector(key,z,waves,scores)
        if not out.isfinite().all():
            raise FloatingPointError("Nonfinite blend")
        match=next((result for prev,result in cache if torch.equal(w,prev)),None)
        if match is None:
            pred=decide(ref,exact(out),side)
            edit=(energy(out-y)/energy(y).clamp_min(1.e-12)).sqrt()
            match=np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32)
            cache.append((w,match))
        ratio=(energy(out-z)/energy(z).clamp_min(1.e-12)).sqrt()
        audit.append(torch.cat((ratio[:,None],w),1))
        results.append(match)
    return results,audit


def stats(values):
    ratio,*rest=torch.cat(values).unbind(1)
    w=torch.stack(rest,1)
    time_mask=w[:,START:START+REGIONS].sum(1)>0
    freq_mask=w[:,START+REGIONS:].sum(1)>0
    return dict(n=len(w),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                unchanged=int((w.sum(1)==0).sum()),raw=int((w[:,0]==1).sum()),
                whole=int((w[:,1:START].sum(1)>0).sum()),local=int((time_mask|freq_mask).sum()),
                dual=int((time_mask&freq_mask).sum()),mixed=int(((w>0).sum(1)>1).sum()),
                action_mass=w.double().sum(0).tolist())


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,held_evaluator=partial(old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
