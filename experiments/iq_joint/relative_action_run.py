"""Fresh U replays and reference-relative intervention targets, measured by a frozen reader."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import step_choice_run as prev
import signed_risk_run as signed
from relative_action import (ARMS,REFS,N,FOLDS,first,group,config,fit_loss,relative,
                             Comparator,Recovery,select,choose,utility,av,risk,base)
from sample_field_run import paired_order
from risk_field_run import clip_folds
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from fit import policy,export,load
from motion_field_run import predict_group

RUN="20261218-phase1-iq-relative-action-wisig-lora-m64-r107"
SHARDS=4
DRAW=2026123121
SEED=2026123122
UPDATES=4800
pool=prev.old.old.pool


def metadata(side,key):
    cfg=prev.metadata(side,"STC0")
    del cfg["factor"],cfg["balanced"]
    path=(b.RUNS/signed.RUN/side/"SRK1"/"final.pt").as_posix()
    del cfg["original_bank"]
    return dict(cfg,stage=key,origin=first(key),shared_prediction=first(key),**config(key),
                seed=SEED,draw_seed=DRAW,steps=UPDATES,epochs=6,packets=1600,
                updates=UPDATES if key==first(key) else 0,sources=[*cfg["sources"],path],
                bank=(b.RUNS/RUN/side).as_posix())


def unoccupied(groups,mates,nl):
    fp=pool.ls.fp
    used=np.r_[fp.subset(nl,len(groups)),fp.draw_ids(groups,mates,nl,fp.OLD_DRAW).ravel(),
               fp.extra_ids(groups,mates,nl,fp.EXTRA).ravel(),fp.fresh(groups,mates,nl).ravel(),
               pool.ls.fresh(groups,mates,nl).ravel(),pool.fresh(groups,mates,nl).ravel(),
               prev.old.old.fresh(groups,mates,nl).ravel(),prev.old.fresh(groups,mates,nl).ravel()]
    free=np.arange(len(mates))<mates
    free[:nl]=False
    free[used]=False
    free[mates[used]]=False
    return free,used


def fresh(groups,mates,nl):
    free,used=unoccupied(groups,mates,nl)
    rng=np.random.default_rng(DRAW)
    ids=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),320,replace=False).reshape(SHARDS,80)
                  for g in np.unique(groups)],1)
    if (ids.shape!=(SHARDS,5,80) or np.intersect1d(ids,np.r_[used,mates[used]]).size or
            len(np.unique(ids))!=1600 or np.any(ids<nl)):
        raise ValueError("Packet or mate overlaps the earlier source fits")
    return ids


def assemble(side):
    net=Recovery(ARMS[0],b.N[side])
    net.library,net.avp=prev.assemble(side)
    folder=b.RUNS/signed.RUN/side/"SRK1"
    m=b.read(folder/"frozen.json")
    if any(m[k]!=v for k,v in signed.metadata(side,"SRK1").items()):
        raise ValueError("Mismatched signed reference")
    teacher=load(folder/"final.pt",risk.Recovery("SRK1",b.N[side]))
    prev.confirm(net.library.original,teacher.library)
    net.srk=teacher.head
    return net.eval().requires_grad_(False)


def effects(reader,exact,clean,stable,proposals):
    # Each record is a candidate of the same physical packet. Candidate index 0 keeps SFD11.
    labels=clean[0].argmax(1)
    ids=torch.arange(len(labels),device=labels.device).repeat_interleave(N)
    values=[]
    for waves,i in zip(proposals.flatten(0,1).split(100),ids.split(100),strict=True):
        logits,_,branches,rel,_=reader(exact(waves))
        correct=(logits.argmax(1)==labels[i]).float()
        distance=F.cosine_similarity(branches,clean[2][i],dim=-1).mean(1)
        temporal=F.cosine_similarity(rel.flatten(1),clean[3][i].flatten(1),dim=1)
        response=F.cosine_similarity(branches[:,:,0],stable[i],dim=2).mean(1)
        values.append(torch.cat((correct[:,None],margin(logits,labels[i])[:,None],
                                 distance,temporal[:,None],response[:,None]),1))
    return torch.cat(values).reshape(len(labels),N,11)


@torch.no_grad()
def prepare(side,index,smoke=False):
    model=assemble(side).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    rows=[]
    n=0
    for clean_wave,y,s,info,last in pool.source_batches(side,index,sampler=fresh,draw=DRAW):
        if int(info[0,2])==0:
            clean=reader(exact(clean_wave))
        z,moves,x,indices=model.measure(y)
        stable=reader(exact(model.library.base.baseline(s)))[2][:,:,0]
        proposals=torch.cat((z[:,None],z[:,None]+moves),1)
        target=effects(reader,exact,clean,stable,proposals)
        if not (x.isfinite().all() and target.isfinite().all()):
            raise FloatingPointError("Nonfinite source comparison")
        if smoke:
            left=av.Recovery("AVP14",b.N[side])
            right=risk.Recovery("SRK1",b.N[side])
            left.library=right.library=model.library.original
            left.head,right.head=model.avp,model.srk
            for col,teacher in enumerate((left,right)):
                other=teacher.eval().requires_grad_(False)(y)
                torch.testing.assert_close(other,proposals[torch.arange(len(y),device=y.device),indices[:,col]],atol=.0007,rtol=.0007)
            parts=model.proposals(y[:6])
            for rule in group(ARMS[0]):
                model.key=rule
                out=choose(rule,*parts)[0]
                if not reader(exact(out))[0].isfinite().all():
                    raise ValueError("Invalid source readout")
                if rule in ("RAC0","RAC7"):
                    torch.testing.assert_close(model(y[:1]),out[:1],atol=.001,rtol=.001)
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append((x.cpu(),target.cpu(),info.cpu(),indices.cpu()))
        n+=len(y)
        if n==len(y) or n%1000==0:
            print("RELATIVE_BANK",side,index,n,flush=True)
    reader.close()
    guard.end_reader(ref)
    if n!=10000:
        raise ValueError("Missing source observations")
    data=[torch.cat(v) for v in zip(*rows,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def bank(side):
    banks=[]
    for i in range(SHARDS):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong relative calibration bank")
        banks.append(q["data"])
    counts=pool.coverage(side,torch.cat([data[2] for data in banks]))
    if counts["U"]["packets"]!=1600:
        raise ValueError("Wrong source population")
    return banks,counts


def replay(info,hit,indices,order,gen,hard):
    # Extra draws are stratified by receiver and paired/individual status.
    # A pair is sampled as one unit. Neither removing nor moving a receiver is allowed.
    left,right=order[:,:24].flatten(),order[:,24:48].flatten()
    if (not torch.equal(info[left]+info.new_tensor([0,0,18,0]),info[right]) or
            not (info[left,2]<6).all()):
        raise ValueError("Unmatched channel redraw")
    solo=order[:,48:].flatten()
    novel=~hit[:,:21].any(1)&hit[:,21:].any(1)
    changed=hit.float()[:,None]-hit.gather(1,indices).float()[:,:,None]
    switch=((changed[left]*changed[right])<0).flatten(1).any(1)
    low=(info[:,3]==2)|(info[:,3]==5)
    pair_weight=1.+3.*(novel[left]|novel[right])+3.*switch+low[left].float()
    solo_weight=1.+3.*novel[solo]+low[solo].float()

    def sample(units,weight):
        take=torch.empty_like(units)
        adjust=torch.empty_like(weight)
        for r in range(FOLDS):
            pos=(info[units,1]==r).nonzero().flatten()
            w=weight[pos] if hard else torch.ones_like(weight[pos])
            sampled=torch.multinomial(w,len(pos),replacement=True,generator=gen)
            take[pos]=pos[sampled]
            adjust[pos]=w.mean()/w[sampled]
        return take,adjust

    p,pw=sample(left,pair_weight)
    q,qw=sample(solo,solo_weight)
    def pack(a,b,c):
        return torch.cat((a.reshape(-1,24),b.reshape(-1,24),c.reshape(-1,52)),1)
    ix=pack(left[p],right[p],solo[q])
    importance=pack(pw,pw,qw)
    counts=[int(novel[ix].sum()),int(switch[p].sum()),int(low[ix].sum()),
            int(novel.sum()),int(switch.sum()),int(low.sum())]
    return ix,importance,counts


@torch.no_grad()
def validate(net,banks,lead,*,group=group,config=config,utility=utility,select=select):
    keys=group(lead)
    rows=[]
    for x,target,info,indices,*extra in banks:
        for j in range(0,len(x),200):
            sl=slice(j,j+200)
            rx=info[sl,1].cuda()
            pos=torch.arange(len(rx),device=rx.device)
            ref=indices[sl].cuda()
            value=utility(net(x[sl].cuda(),ref,*(q[sl].cuda() for q in extra))[rx,pos])[None]
            hits=target[sl,:,0].cuda().bool()
            novel=~hits[:,:21].any(1)&hits[:,21:].any(1)
            entries=[rx,info[sl,3].cuda(),novel]
            for key in keys:
                cfg=config(key)
                h=REFS.index(cfg["reference"])
                chosen=select(value,ref,h,cfg["rule"])
                before=hits[pos,ref[:,h]]
                after=hits[pos,chosen]
                entries.extend((before,chosen!=ref[:,h],~before&after,before&~after,novel&after))
            rows.append(torch.stack(entries,1).cpu())
    data=torch.cat(rows)
    result=[]
    for r in range(FOLDS):
        for v in range(-1,6):
            local=data[(data[:,0]==r)&(data[:,1]==v)]
            nv,*stats=local[:,2:].sum(0).tolist()
            for i,k in enumerate(keys):
                prior,active,fix,harm,new=stats[5*i:5*i+5]
                result.append(dict(arm=k,rx=r,scene=v,n=len(local),prior=prior,novel=nv,
                                   active=active,fix=fix,harm=harm,new_fix=new))
    return result


def optimize(side,lead,banks,counts,cfg,*,factory=Comparator,loss_fn=fit_loss,clip=clip_folds,scene_weight=None):
    torch.manual_seed(SEED)
    order_gen=torch.Generator().manual_seed(SEED)
    replay_gen=torch.Generator().manual_seed(SEED+1)
    net=factory().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00001)
    step=0
    history=[]
    visits=torch.zeros(6,dtype=torch.long)
    replays=torch.zeros(7,dtype=torch.long)
    start=time.monotonic()
    for _ in range(6):
        total=0.
        for j in torch.randperm(SHARDS,generator=order_gen).tolist():
            x,t,info,ref,*extra_inputs=banks[j]
            order=paired_order(info,order_gen)
            extra,weights,observed=replay(info,t[...,0].bool(),ref,order,replay_gen,cfg["hard"])
            visits+=torch.tensor(observed)
            replays+=torch.bincount(info[extra.flatten(),3]+1,minlength=7)
            # Alternate a base pass with its additional matched steps.
            batches=torch.stack((order,extra),1).flatten(0,1)
            mass=torch.stack((torch.ones_like(weights),weights),1).flatten(0,1)
            for ix,w in zip(batches,mass,strict=True):
                opt.zero_grad(set_to_none=True)
                anchor=ref[ix].cuda()
                raw=net(x[ix].cuda(),anchor,*(q[ix].cuda() for q in extra_inputs))
                if scene_weight is not None:
                    w=w*scene_weight(info[ix,3])
                loss,parts=loss_fn(raw,t[ix].cuda(),anchor,info[ix,1].cuda(),w.cuda(),cfg["guide"])
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite relative loss")
                loss.backward()
                clip(net)
                opt.step()
                sched.step()
                step+=1
                total+=parts
                if step in (1,10) or step%400==0:
                    print("FIT",side,lead,step,parts.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/800).tolist())
    if step!=UPDATES or int(replays.sum())!=240000:
        raise ValueError("Incomplete paired replay")
    names=("extra_novel","extra_flip_pairs","extra_low","base_novel","base_flip_pairs","base_low")
    counts["replay"]=dict(zip(names,visits.tolist(),strict=True),extra_clean_and_scenes=replays.tolist())
    u=counts["U"]
    u["clean"]+=int(replays[0])
    u["corrupt"]+=int(replays[1:].sum())
    u["noise_twins"]+=step//2*24
    u["scenes"]=[a+b for a,b in zip(u["scenes"],replays[1:].tolist(),strict=True)]
    secs=time.monotonic()-start
    return net.eval(),history,secs


def fit(side,lead):
    banks,counts=bank(side)
    net,history,secs=optimize(side,lead,banks,counts,config(lead))
    diagnostics=validate(net,banks,lead)
    model=assemble(side)
    freeze(side,lead,model,net,history,secs,diagnostics,counts)


def freeze(side,lead,model,net,history,secs,diagnostics,counts,*,run_id=RUN,group=group,metadata=metadata):
    peak=torch.cuda.max_memory_allocated()//2**20
    model.head=net.cpu()
    for key in group(lead):
        dest=b.RUNS/run_id/side/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),
               seconds=secs if key==lead else 0.,peak_MiB=peak if key==lead else 0))
        print("FROZEN",side,key,flush=True)
    b.save(b.RUNS/run_id/side/lead/"receiver.json",diagnostics)


@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side,*,config=config,select=select,choose=choose):
    z,moves,scores=net.proposals(y)
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite relative risk")
    raw=prev.decide(ref,exact(y),side)
    cache={}
    outputs=[]
    audit=[]
    for key in keys:
        cfg=config(key)
        h=REFS.index(cfg["reference"])
        idx=select(scores[...,:-1],scores[0,...,-1].long(),h,cfg["rule"])
        same=idx==scores[0,:,h,-1].long()
        shared=next((k for k in cache if torch.equal(cache[k][0],idx)),None)
        if shared is None:
            out,w=choose(key,z,moves,scores)
            if not out.isfinite().all():
                raise FloatingPointError("Nonfinite relative correction")
            pred=prev.decide(ref,exact(out),side)
            edit=(av.energy(out-y)/av.energy(y).clamp_min(1.e-12)).sqrt()
            ratio=(av.energy(out-z)/av.energy(z).clamp_min(1.e-12)).sqrt()
            result=np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32)
            cache[key]=(idx,result,ratio,w)
            shared=key
        _,output,ratio,w=cache[shared]
        outputs.append(output)
        audit.append(torch.cat((same.float()[:,None],ratio[:,None],w),1))
    return outputs,audit


def stats(values):
    result=prev.stats([v[:,1:] for v in values])
    result["kept_reference"]=int(sum(v[:,0].sum() for v in values))
    return result


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Not an owner")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,
                      held_evaluator=partial(prev.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
