"""Matched paired-noise training under controlled source-only receiver responses."""
import sys
import time
from functools import partial
import numpy as np
import torch
import bindings as b
import raw_return as m
import margin_transfer_run as old
import packet_diversity_run as fixed
from branch_calibration_run import branch
from raw_return import ARMS,Recovery,choose,config,first,group,N
from margin_transfer import FOLDS,prediction
from margin_transfer_run import (exposures,paired_indices,objective,batches,packet_status,
                                 EPOCHS,SEED,DRAW,REDRAW,SHARDS,STEPS,BATCH,FIELDS)
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from risk_field_run import clip_folds
from motion_field_run import predict_group
from fit import export,policy
from native_detail_run import evaluate as original_evaluate
from common_repair_run import held_group

RUN="20261219-phase1-iq-raw-return-wisig-lora-m32-r137"
evaluate=partial(old.old.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.old.stats,actions=N)


def metadata(side,key):
    spec=fixed.metadata(side,"PDV0")
    path=b.RUNS/fixed.RUN/side/"PDV0"/"final.pt"
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                reader_seed=spec["reader_seed"],seed=SEED,draw_seed=DRAW,redraw=REDRAW,
                epochs=EPOCHS,batch=BATCH,steps=STEPS,updates=STEPS if key==first(key) else 0,
                packets=1200,bank=(b.RUNS/RUN/side).as_posix(),parent="PDV4",
                sources=[*spec["sources"],path.as_posix()],candidates=N+1,simulation=True,
                paired=True,U_label_reads=0,target_reads=0,f_updated=False,
                labelled_identity_updates=0,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def response(x,ids):
    # Fixed synthetic FIR and conjugate leakage per source packet. Same for x, s and both draws.
    h=ids[:,None].long()
    def coefficient(seed,scale):
        phase=((h*seed+seed**2)%65537).float()*(2.*torch.pi/65537.)
        return torch.polar(torch.full_like(phase,scale),phase)
    return (x+coefficient(24103,.06)*m.delay(x,1)+coefficient(47189,.04)*m.delay(x,-2)
            +coefficient(9973,.025)*x.conj())


def consensus(t,shift):
    # A recovery must satisfy both references. Losing either previously supported label costs one.
    a,b0=t[:,:,0],shift[:,:,0]
    event=((a==1)&(b0==1)).float()+2.*((a==2)|(b0==2)).float()
    return torch.cat((event[:,:,None],torch.minimum(t[:,:,1:],shift[:,:,1:])),2)


@torch.no_grad()
def measure(net,reader,exact,x,y,s,ids):
    teacher=reader(exact(x))[:2]
    alternate=reader(exact(response(x,ids)))[:2]
    def observe(z,signal):
        a,waves,state,delta=net.observe(z)
        whole=torch.cat((a[:,None],waves),1)
        records=[reader(exact(q))[:2] for q in whole.flatten(0,1).split(70)]
        logits,h=[torch.cat(t).reshape(len(x),N+1,-1) for t in zip(*records,strict=True)]
        def bins(v):
            return v.abs().square().reshape(len(v),16,-1).mean(2)
        noise=(bins(z-signal)/(bins(signal)+1.e-6)).log1p().clamp_max(5.)
        return (state,delta,noise,old.targets(logits,h,*teacher),old.targets(logits,h,*alternate))
    agreement=teacher[0].argmax(1)==alternate[0].argmax(1)
    return (*observe(y,s)[:4],*observe(response(y,ids),response(s,ids)),agreement)


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    data=[]
    count=0
    for x,y,s,info in exposures(side,index):
        batch=measure(model,reader,exact,x,y,s,info[:,0])
        data.append([t.cpu() for t in (*batch,info)])
        count+=len(y)
        if count==len(y) or count%1110==0:
            print("MEASURE",side,index,count,flush=True)
    reader.close()
    guard.end_reader(ref)
    tensors=[torch.cat(q) for q in zip(*data,strict=True)]
    if not all(t.isfinite().all() for t in tensors):
        raise FloatingPointError("Nonfinite source responses")
    paired_indices(tensors[-1])
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=tensors),f)


def rotation(ids,code):
    rank=ids.unique(return_inverse=True)[1]
    return (rank+code%18)%2


def bank(side,key):
    shards=[]
    offsets=[]
    for index in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{index}.pt"
        q=torch.load(str(p),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=index or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Source measurement mismatch")
        data=q["data"]
        offsets.append([v+index*5550 for v in paired_indices(data[-1])])
        shards.append(data)
    x,d,level,target,u,e,level2,original,shifted,agreement,info=[torch.cat(q) for q in zip(*shards,strict=True)]
    groups=old.old.sorted_indices(offsets)
    left,right,single=groups
    ids,rx,code,scene=info.unbind(1)
    if (len(ids)!=44400 or ids.unique().numel()!=1200 or ids.min()<b.ROLES[side][0] or
            torch.bincount(rx).tolist()!=[8880]*5 or
            torch.bincount(scene+1).tolist()!=[1200,4800,4800,9600,4800,4800,14400]):
        raise ValueError("Mismatched physical exposure")
    mate=torch.arange(len(ids))
    mate[left],mate[right]=right,left
    swap=rotation(ids,code)
    if not torch.equal(swap,swap[mate]) or swap.sum()!=22200:
        raise ValueError("Unbalanced or broken noise pair")
    cfg=config(key)
    augmented={"original":original,"shifted":shifted,"consensus":consensus(original,shifted),
               "natural":target}[cfg["reference"]]
    def totals(t):
        events=t[code<36,:,0]
        return dict(by_action_fix=(events==1).sum(0).tolist(),by_action_harm=(events==2).sum(0).tolist(),
                    status=torch.bincount(packet_status(events),minlength=4).tolist())
    counts=dict(U=dict(packets=1200,unique=43200,noise_pairs=21600,clean=1200*EPOCHS,
                       corrupt=43200*EPOCHS,scenes=torch.bincount(scene+1).tolist()[1:],
                       stress_rows=22200*EPOCHS if cfg["stress"] else 0),
                agreement_clean=int(agreement[single].sum()),**totals(target))
    if cfg["stress"]:
        counts["augmented"]=totals(augmented)
    values=[v.cuda() for v in (x,d,target,level,rx,target[mate])]
    if cfg["stress"]:
        extra=(u,e,augmented,level2,rx,augmented[mate])
        values=[torch.cat((v,w.cuda())) for v,w in zip(values,extra,strict=True)]
    return values,groups,counts,swap.cuda()


def smoke(side):
    key=ARMS[12]
    model=assemble(side,key).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    stream=exposures(side,0)
    left,right=next(stream),next(stream)
    if not torch.equal(left[0],right[0]) or not torch.equal(left[2],right[2]):
        raise ValueError("Changed waveform or channel across twin draws")
    clean,y,s,info=[torch.cat((a[:8],b0[:8])) for a,b0 in zip(left,right,strict=True)]
    _,_,_,_,x,d,level,t0,t1,_=measure(model,reader,exact,clean,y,s,info[:,0])
    t=consensus(t0,t1)
    reader.close()
    loss,values=objective(model.risk(x,d),t,level,info[:,1],t.roll(8,0),config(key))
    loss.backward()
    norm=clip_folds(model.risk)
    if norm.max()<=0 or not values.isfinite().all() or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid risk or generator gradients")
    torch.optim.AdamW(model.risk.parameters(),lr=.0004).step()
    with torch.inference_mode():
        parts=model.proposals(y)
        torch.testing.assert_close(parts[0],model.parent(y))
        if not torch.equal(parts[1][:,0],y):
            raise ValueError('Literal IQ was changed')
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
    results,_=evaluate(model,group(key),y,ref,exact,side)
    ordinary,_=original_evaluate(model,group(key),y,ref,exact,side,selector=choose)
    for actual,expected in zip(results,ordinary,strict=True):
        np.testing.assert_allclose(actual,expected,rtol=.00001,atol=.00001)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,values.tolist(),flush=True)


@torch.no_grad()
def diagnostics(net,values,key):
    x,d,t,_,rx,_=values
    rows={k:[] for k in group(key)}
    for start in range(0,len(x),512):
        cut=slice(start,start+512)
        scores=prediction(net(x[cut],d[cut]),config(key))
        held=scores[rx[cut],torch.arange(len(scores[0]),device=x.device)]
        for k in group(key):
            # One withheld head per source receiver. No fold dispersion is available here.
            idx=m.select(k,held[None])
            events=t[cut,:,0].gather(1,(idx-1).clamp_min(0)[:,None]).flatten()
            rows[k].append(torch.stack((rx[cut],idx,events*(idx>0)),1).cpu())
    summary={}
    for k,parts in rows.items():
        rx,idx,event=torch.cat(parts).unbind(1)
        summary[k]=[dict(n=int((rx==i).sum()),active=int(((idx>0)&(rx==i)).sum()),
                         fix=int(((event==1)&(rx==i)).sum()),harm=int(((event==2)&(rx==i)).sum()))
                    for i in range(FOLDS)]
    return summary


def fit(side,key):
    start=time.monotonic()
    values,groups,counts,swap=bank(side,key)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.risk.train().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for idx in batches(groups,gen).cuda():
            if config(key)['stress']:
                idx=idx+44400*((swap[idx]+epoch)%2)
            x,d,truth,level,rx,mate=[v[idx] for v in values]
            opt.zero_grad(set_to_none=True)
            loss,record=objective(net(x,d),truth,level,rx,mate,config(key))
            if not record.isfinite().all():
                raise FloatingPointError("Invalid risk training")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            step+=1
            total+=record
            if step in (1,10) or step%300==0:
                print("FIT",side,key,step,record.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/150).tolist())
    counts["held_head"]=diagnostics(net.eval(),[v[:44400] for v in values],key)
    if step!=STEPS:
        raise ValueError("Incomplete training")
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    seconds=time.monotonic()-start
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Group leader only")
    if stage=="train":
        return fit(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=stats,
                  held_evaluator=partial(held_group,selector=choose,anchor_name="PDV4"))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
