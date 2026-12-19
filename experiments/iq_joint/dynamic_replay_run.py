"""Refresh source draws every epoch while keeping the receiver, packet and channel fixed."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import bindings as b
import dynamic_replay as m
import joint_outcomes_run as stable
import raw_return_run as stored
from raw_return import rms
from joint_outcomes_run import (fixed,branch,exposures,old,packet_status,batches,FOLDS,
                                EPOCHS,SEED,DRAW,REDRAW,STEPS,BATCH,measured)
from dynamic_replay import ARMS,Recovery,choose,config,first,group,N,prediction
from risk_field import FoldLinear
from risk_field_run import clip_folds
from fingerprint_preserve import FrozenReadout,SEQ,TIME,PA,FREQ,RESPONSE
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate

RUN="20261219-phase1-iq-dynamic-replay-wisig-lora-m48-r139"
SHARDS=24
BLOCK=5
SEED_FRESH=2026123401
FIELDS=stable.FIELDS+("physical","fingerprint")
LAYERS=(SEQ,TIME,PA,FREQ,RESPONSE)
EXTRA=32+len(LAYERS)
evaluate=partial(old.old.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.old.stats,actions=N)


def metadata(side,key):
    return dict(stable.metadata(side,"JOC0"),stage=key,origin=first(key),shared_prediction=first(key),
                updates=STEPS if key==first(key) else 0,refresh=(b.RUNS/RUN/side).as_posix(),
                fresh_seed=SEED_FRESH,block=BLOCK,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def source(side,index):
    p=b.RUNS/stored.RUN/side/f"shard{index}.pt"
    rec=torch.load(str(p),map_location="cpu",weights_only=True,mmap=True)
    if rec["index"]!=index or rec["meta"]!=stored.metadata(side,"RWR0"):
        raise ValueError("Mismatched source side or generator")
    info=rec["data"][-1]
    left,_,_=stored.paired_indices(info)
    return info,info[left]


def relative_gain(distance):
    base=distance[:,:1]
    return (base-distance[:,1:])/(base+distance[:,1:]+1.e-6)


def blocks(v):
    return v.abs().square().reshape(*v.shape[:-1],16,-1).mean(-1)


def damage(waves,ref):
    residual=waves-ref[:,None]
    return torch.cat((relative_gain(blocks(residual)),
                      relative_gain(blocks(torch.fft.fft(residual,norm="ortho")))),2)


def teacher(reader,exact,x):
    logits,h,features,*_=reader(exact(x))
    return logits,h,features[:,:,LAYERS,:]


@torch.no_grad()
def measure(model,reader,exact,y,s,reference,clean):
    a,waves,x,d=model.observe(y)
    waves=torch.cat((a[:,None],waves),1)
    records=[teacher(reader,exact,q) for q in waves.flatten(0,1).split(70 if y.size(1)>256 else 384)]
    logits,h,features=[torch.cat(v).unflatten(0,(len(y),N+1)) for v in zip(*records,strict=True)]
    t=old.targets(logits,h,*clean[:2])
    level=(blocks(y-s)/(blocks(s)+1.e-6)).log1p().clamp_max(5.)
    # The clean segment and layer must agree before pooling distances over segments.
    distance=(1.-F.cosine_similarity(features,clean[2][:,None],dim=-1)).clamp_min(0.).mean(2)
    extra=torch.cat((damage(waves,reference),relative_gain(distance)),2)
    return x,d,t,level,extra


def fresh_seed(shard,epoch):
    if not 0<=shard<stored.SHARDS or not 1<=epoch<EPOCHS:
        raise ValueError("Invalid dynamic source slot")
    return SEED_FRESH+(epoch-1)*stored.SHARDS+shard


@torch.no_grad()
def channels(side,index,model,reader,exact,batch):
    info,ids=source(side,index)
    cursor=0
    samples=[]
    for x,y,s,meta in exposures(side,index):
        if not torch.equal(meta.cpu(),info[cursor:cursor+len(x)]):
            raise ValueError("Wrong original packet, scene or channel")
        cursor+=len(x)
        if int(meta[0,2])<18:
            samples.append((x,s,rms(y-s),meta))
    x,s,scale,observed=[torch.cat(q) for q in zip(*samples,strict=True)]
    order=(observed[:,0]*37+observed[:,2]).argsort()
    if cursor!=5550 or not torch.equal(observed[order].cpu(),ids):
        raise ValueError("Source slots incomplete")
    x,s,scale=(v[order] for v in (x,s,scale))
    if not torch.equal(x.view(150,18,-1),x[::18,None].expand(-1,18,-1)):
        raise ValueError("Clean packet changed with channel")
    refs=[teacher(reader,exact,q) for q in x[::18].split(batch)]
    clean=[torch.cat(q).repeat_interleave(18,0) for q in zip(*refs,strict=True)]
    reference=torch.cat([model.parent(t) for t in s.split(batch)])
    return ids,s,scale,reference,clean


@torch.no_grad()
def prepare(side,index):
    block,shard=divmod(index,stored.SHARDS)
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    batch=32 if side=="lora" else 192
    ids,s,scale,reference,clean=channels(side,shard,model,reader,exact,batch)
    print("CHANNELS",side,index,len(s),flush=True)
    begin=time.monotonic()
    rows=[]
    for epoch in range(1+BLOCK*block,1+BLOCK*(block+1)):
        gen=torch.Generator(device="cuda").manual_seed(fresh_seed(shard,epoch))
        parts=[]
        # Each noisy example is simulated once and shared by all fitted arms.
        for start in range(0,len(s),batch):
            sl=slice(start,start+batch)
            signal=s[sl]
            for _ in range(2):
                noise=torch.randn(signal.shape,device=s.device,dtype=s.dtype,generator=gen)
                y=signal+scale[sl]*noise
                row=measure(model,reader,exact,y,signal,reference[sl],[v[sl] for v in clean])
                parts.append(tuple(t.cpu() for t in row))
        twin=[torch.stack((torch.cat(v[::2]),torch.cat(v[1::2]))) for v in zip(*parts,strict=True)]
        if (not all(t.isfinite().all() for t in twin) or torch.equal(twin[0][0],twin[0][1])
                or twin[4].shape!=(2,2700,N,EXTRA)):
            raise ValueError("Invalid redraw or auxiliary measurements")
        rows.append(twin)
        print("REDRAW",side,index,epoch,len(rows)*5400,round(time.monotonic()-begin,2),
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    reader.close()
    guard.end_reader(ref)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),ids=ids,rows=rows),f)


def challenge(truth):
    e=truth[...,0]
    return 3.*(e==1).any(-1)+2.*(e==2).any(-1)+truth[...,1].abs().amax(-1)


def allocation(ids,priority,epoch):
    # Change the frequency of source channel pairs only inside the same receiver and scene.
    gen=torch.Generator().manual_seed(SEED_FRESH+1000+epoch)
    idx=torch.arange(len(ids))
    domain=ids[:,1]*6+ids[:,3]
    for k in domain.unique():
        slots=(domain==k).nonzero().flatten()
        replace=slots[torch.randperm(len(slots),generator=gen)[:len(slots)//2]]
        pick=torch.multinomial(1.+priority[slots],len(replace),replacement=True,generator=gen)
        idx[replace]=slots[pick]
    if not torch.equal(domain,domain[idx]):
        raise ValueError("Hard replay changed data roles")
    return idx


def original(side):
    values,groups,counts=measured(side)
    ids=torch.cat([source(side,j)[1] for j in range(stored.SHARDS)])
    left,right,single=groups
    perm=torch.cat((left,right,single))
    original=[v.cpu()[perm] for v in values[:5]]
    if len(ids)!=21600 or not torch.equal(original[4][:21600],ids[:,1]):
        raise ValueError("Wrong ordered cohort")
    return original,ids,counts


def refreshed(side,ids,epoch):
    block,offset=divmod(epoch-1,BLOCK)
    chunks=[]
    for shard in range(stored.SHARDS):
        index=block*stored.SHARDS+shard
        path=b.RUNS/RUN/side/f"shard{index}.pt"
        rec=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
        if (rec['index']!=index or rec['meta']!=metadata(side,ARMS[0]) or
                not torch.equal(rec['ids'],ids[shard*2700:(shard+1)*2700])):
            raise ValueError("Receiver, waveform or draw mismatch")
        chunks.append(rec['rows'][offset])
    return [torch.cat(q,1) for q in zip(*chunks,strict=True)]


def epoch_data(side,ids,base,cfg,epoch):
    if epoch==0:
        return base+[None],dict(unique=43200,retained=0,redrawn=0,slots=21600)
    x,d,t,level,extra=refreshed(side,ids,epoch)
    n=len(ids)
    priority=challenge(base[2][:2*n].view(2,n,N,4))
    keep=priority.argmax(0)*n+torch.arange(n)
    order=torch.arange(n)
    if cfg["replay"]=="hard":
        order=allocation(ids,priority.amax(0),epoch)
    mixed=cfg["replay"]=="retain"
    def combine(v,fixed):
        first=fixed[keep] if mixed else v[0,order]
        return torch.cat((first,v[1,order],fixed[2*n:]))
    x,d,t,level=[combine(v,f) for v,f in zip((x,d,t,level),base[:4],strict=True)]
    aux=extra.flatten(0,1) if cfg["physical"] or cfg["fingerprint"] else None
    if aux is not None and cfg["replay"]!="fresh":
        raise ValueError("Auxiliary targets must follow both original fresh slots")
    slots=order.unique().numel()
    ret=n if mixed else 0
    return [x,d,t,level,base[4],aux],dict(unique=2*slots-ret,retained=ret,redrawn=2*n-ret,slots=slots)


def objective(net,head,x,d,t,level,rx,cfg,extra,*,pairs=144):
    if extra is None:
        loss,record=stable.objective(net(x,d),t,level,rx,cfg,pairs=pairs)
        return loss,torch.cat((record,record.new_zeros(2)))
    output,forecast=net(x,d,auxiliary=head)
    loss,record=stable.objective(output,t,level,rx,cfg,pairs=pairs)
    # Clean examples carry only the common objective, never a fabricated physical target.
    n=2*pairs
    mask=torch.arange(FOLDS,device=x.device)[:,None]!=rx[None,:n]
    sq=(forecast[:,:n]-extra[None]).square()
    def mean(error):
        return (error.mean((2,3))*mask).sum(1)/mask.sum(1).clamp_min(1)
    phys=mean(sq[...,:32])
    identity=mean(sq[...,32:])
    loss=loss+(cfg['physical']*phys+cfg['fingerprint']*identity).sum()
    return loss,torch.cat((record,torch.stack((phys.mean(),identity.mean())).detach()))


def smoke(side):
    key=ARMS[20]
    model=assemble(side,key).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    with torch.no_grad():
        ids,signals,scale,prior,guide=channels(side,0,model,reader,exact,32 if side=="lora" else 192)
        gen=torch.Generator(device="cuda").manual_seed(fresh_seed(0,1))
        s=signals[:8].repeat(2,1)
        y=s+scale[:8].repeat(2,1)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
        x,d,t,level,extra=measure(model,reader,exact,y,s,prior[:8].repeat(2,1),
                                  [torch.cat([v[:8]]*2) for v in guide])
        rx=ids[:8,1].cuda().repeat(2)
    reader.close()
    head=FoldLinear(96,EXTRA).cuda()
    loss,values=objective(model.risk,head,x,d,t,level,rx,config(key),extra,pairs=8)
    loss.backward()
    params=nn.ModuleList([model.risk,head])
    norm=clip_folds(params)
    if (norm.max()<=0 or head.weight.grad.norm()<=0 or not values.isfinite().all()
            or any(p.grad is not None for p in model.parent.parameters())):
        raise ValueError("Invalid replay or generator gradients")
    torch.optim.AdamW(params.parameters(),lr=.0004).step()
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
    base,ids,counts=original(side)
    cfg=config(key)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.risk.train().cuda()
    head=FoldLinear(96,EXTRA).cuda() if cfg['physical'] or cfg['fingerprint'] else None
    modules=nn.ModuleList([net,head]) if head is not None else net
    opt=torch.optim.AdamW(modules.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    order=torch.Generator().manual_seed(SEED)
    groups=(torch.arange(21600),torch.arange(21600,43200),torch.arange(43200,44400))
    history=[]
    draws=[]
    steps=0
    for epoch in range(EPOCHS):
        values,draw=epoch_data(side,ids,base,cfg,epoch)
        x,d,t,level,rx=values[:5]
        events=t[:43200,:,0].long()
        if ((events==1).any(1)&(events==2).any(1)).any():
            raise ValueError("Invalid clean agreement events")
        sign=stable.signed(events)
        draws.append(dict(epoch=epoch+1,**draw,flips=int((sign[:21600]*sign[21600:]<0).sum()),
                          status=torch.bincount(packet_status(events),minlength=4).tolist()))
        tensors=[v.cuda() for v in (x,d,t,level,rx)]
        extra=values[-1].cuda() if values[-1] is not None else None
        total=torch.zeros(len(FIELDS),device="cuda")
        for idx in batches(groups,order).cuda():
            opt.zero_grad(set_to_none=True)
            aux=extra[idx[:288]] if extra is not None else None
            loss,record=objective(net,head,*[v[idx] for v in tensors],cfg,aux)
            if not record.isfinite().all():
                raise FloatingPointError("Invalid training loss")
            loss.backward()
            clip_folds(modules if extra is not None else net)
            opt.step()
            sched.step()
            steps+=1
            total+=record
        history.append((total/150).tolist())
        del tensors,extra,values,x,d,t,level,rx
        print("FIT",side,key,steps,history[-1],round(time.monotonic()-start,2),flush=True)
    counts["epochs"]=draws
    counts["U"]["unique"]=sum(r['unique'] for r in draws)
    counts["U"]["noise_pairs"]=sum(r['slots'] for r in draws)
    counts["held_head"]=diagnostics(net.eval(),[v.cuda() for v in base]+[None],key)
    if steps!=STEPS:
        raise ValueError("Incomplete replay training")
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    seconds=time.monotonic()-start
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in modules.parameters()),
               auxiliary=sum(p.numel() for p in head.parameters()) if head is not None else 0,
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[5:]))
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
