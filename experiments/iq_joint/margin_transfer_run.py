"""Estimate how the reference identity responds to candidate waveforms on disjoint source U."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import margin_transfer as m
import fingerprint_experts_run as frozen
import edit_risk_run as old
import joint_response_run as jr
from margin_transfer import ARMS,Recovery,choose,config,first,group,N,FOLDS
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from risk_field_run import clip_folds
from motion_field_run import predict_group
from fit import export,load,policy
from native_detail_run import evaluate as original_evaluate
from common_repair_run import held_group

RUN="20261219-phase1-iq-margin-transfer-wisig-lora-m32-r135"
SHARDS=8
EPOCHS=16
SEED=2026123251
DRAW=2026123252
REDRAW=2026123262
STEPS=150*EPOCHS
BATCH=296
FIELDS=("loss","event","margin","rank","geometry","status","conditional","twins","noise")
evaluate=partial(old.evaluate,selector=m.select,actions=N)
stats=partial(old.stats,actions=N)


def metadata(side,key):
    base=frozen.metadata(side,"FPE12")
    path=b.RUNS/frozen.RUN/side/"FPE12"/"final.pt"
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,draw_seed=DRAW,redraw=REDRAW,epochs=EPOCHS,batch=BATCH,steps=STEPS,
                updates=STEPS if key==first(key) else 0,bank=(b.RUNS/RUN/side).as_posix(),
                sources=[*base["sources"],path.as_posix()],parent_bank=base["bank"],
                candidates=N+1,simulation=config(key)["twins"],paired=config(key)["twins"],
                specialize=None,**config(key))


def assemble(side,key):
    base=b.RUNS/frozen.RUN/side/"FPE12"
    meta=b.read(base/"frozen.json")
    if any(meta[k]!=v for k,v in frozen.metadata(side,"FPE12").items()):
        raise ValueError("Mismatched generator or source contract")
    if meta["updates"]!=2280 or any(meta[k] for k in ("U_label_reads","target_reads","f_updated")):
        raise ValueError("Generator must be a source-only final checkpoint")
    net=Recovery(key,b.N[side])
    load(base/"final.pt",net.experts).eval().requires_grad_(False)
    return net


def fresh(groups,mates,nl):
    # Use the other end of a historical U pair. Exclude both ends of the FPE training set.
    original=jr.upstream.fresh(groups,mates,nl)[:,:,:60]
    left=jr.fresh(groups,mates,nl).ravel()
    ix=mates[original]
    if (ix.shape!=(4,5,60) or len(np.unique(ix))!=1200 or np.any(ix<nl)
            or not np.array_equal(mates[ix],original) or not np.array_equal(groups[ix],groups[original])
            or np.intersect1d(ix,np.r_[original.ravel(),left,mates[left]]).size):
        raise ValueError("Overlapping receiver, generator or source packet")
    return ix.reshape(4,5,2,30).transpose(0,2,1,3).reshape(SHARDS,5,30)


def ids_for(side):
    base=b.source_parent(side)
    mates=np.load(base/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,_=jr.upstream.pool.load_order(side,base,mates,nl)
    return fresh(groups,mates,nl)


def exposures(side,index):
    gen=torch.Generator(device="cuda").manual_seed(REDRAW+index)
    for x,y,s,info,_ in jr.upstream.pool.source_batches(side,index,sampler=fresh,draw=DRAW):
        code=int(info[0,2])
        if code==24:
            info=info.clone()
            info[:,2]=36
        yield x,y,s,info
        if 6<=code<18:
            noise=(y-s).abs().square().mean(1,True).sqrt()
            z=s+noise*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
            other=info.clone()
            other[:,2]+=18
            yield x,z,s,other


def packet_status(event):
    gain=(event==1).any(1)
    harmed=(event==2).any(1)
    fatal=(event==2).all(1)
    return gain.long()+2* harmed.long()+fatal.long()


def targets(logits,h,teacher,joint):
    # All quantities compare to the frozen clean prediction from the same physical packet.
    label=teacher.argmax(1)
    win=logits.argmax(2)==label[:,None]
    base=win[:,:1]
    event=(win&~base).long()+2*(base&~win).long()
    z=margin(logits.flatten(0,1),label.repeat_interleave(N+1)).reshape(len(h),N+1)
    gap=(z-z[:,:1]).tanh()
    soft=(2.*z).sigmoid()
    distance=1.-F.cosine_similarity(h,joint[:,None],dim=-1)
    closer=((distance[:,:1]-distance)/(distance[:,:1]+.015)).tanh()
    return torch.stack((event.float(),gap,soft-soft[:,:1],closer),2)[:,1:]


@torch.no_grad()
def measure(net,reader,exact,x,y,s):
    a,edits,state,delta=net.observe(y)
    clean=reader(exact(x))
    waves=torch.cat((a[:,None],a[:,None]+edits),1)
    records=[reader(exact(q))[:2] for q in waves.flatten(0,1).split(70)]
    logits,h=[torch.cat(t).reshape(len(x),N+1,-1) for t in zip(*records,strict=True)]
    target=targets(logits,h,clean[0],clean[1])
    def bins(v):
        return v.abs().square().reshape(len(v),16,-1).mean(2)
    noise=(bins(y-s)/(bins(s)+1.e-6)).log1p().clamp_max(5.)
    return state,delta,target,noise


def paired_indices(info):
    ids,rx,code,scene=info.unbind(1)
    if (len(info)!=5550 or code.min()!=0 or code.max()!=36 or ids.unique().numel()!=150 or
            torch.unique(ids*37+code).numel()!=5550):
        raise ValueError("Incomplete paired U coverage")
    indices=(ids*37+code).argsort().reshape(150,37)
    left,right,single=indices[:,:18].flatten(),indices[:,18:36].flatten(),indices[:,36]
    if (not torch.equal(info[right],info[left]+info.new_tensor([0,0,18,0]))
            or not torch.equal(rx[indices],rx[single,None].expand_as(indices))
            or not (scene[single]==-1).all()):
        raise ValueError("Wrong twin or receiver")
    return left,right,single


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
        batch=measure(model,reader,exact,x,y,s)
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


def bank(side):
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
    x,d,target,level,info=[torch.cat(q) for q in zip(*shards,strict=True)]
    groups=old.sorted_indices(offsets)
    left,right,single=groups
    ids,rx,code,scene=info.unbind(1)
    if (len(ids)!=44400 or ids.unique().numel()!=1200 or ids.min()<b.ROLES[side][0] or
            torch.bincount(rx).tolist()!=[8880]*5 or
            torch.bincount(scene+1).tolist()!=[1200,4800,4800,9600,4800,4800,14400]):
        raise ValueError("Mismatched physical exposure")
    mate=torch.arange(len(ids))
    mate[left],mate[right]=right,left
    events=target[code<36,:,0]
    counts=dict(U=dict(packets=1200,unique=43200,noise_pairs=21600,clean=1200*EPOCHS,
                        corrupt=43200*EPOCHS,scenes=torch.bincount(scene+1).tolist()[1:]),
                by_action_fix=(events==1).sum(0).tolist(),by_action_harm=(events==2).sum(0).tolist(),
                status=torch.bincount(packet_status(events),minlength=4).tolist())
    return [v.cuda() for v in (x,d,target,level,rx,target[mate])],groups,counts


def batches(groups,gen):
    left,right,single=groups
    order=torch.randperm(len(left),generator=gen).view(150,144)
    clean=single[torch.randperm(len(single),generator=gen)].view(150,8)
    return torch.cat((left[order],right[order],clean),1)

def objective(output,truth,level,rx,mate,cfg):
    local,status=output
    allowed=torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]
    def reduce(t,which=None):
        mask=allowed if which is None else allowed&which[None]
        rows=t.reshape(FOLDS,len(rx),-1).mean(2)
        return (rows*mask).sum(1)/mask.sum(1).clamp_min(1)
    def weighted_ce(logits,labels):
        y=labels[None].expand(FOLDS,*labels.shape)
        ce=-logits.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
        return reduce(ce*torch.where(y>0,m.BOOST,1.))
    def differences(t):
        return t.unsqueeze(-1)-t.unsqueeze(-2)
    event=truth[:,:,0].long()
    all_events=packet_status(event)
    outcome=weighted_ce(local[...,:3],event)
    kind=weighted_ce(status[:,:,:4],all_events)
    # Conditional loss only on packets where that event is available.
    correct=F.binary_cross_entropy_with_logits(local[...,6],(event==1).float()[None].expand_as(local[...,6]),reduction="none")
    injury=F.binary_cross_entropy_with_logits(local[...,7],(event==2).float()[None].expand_as(local[...,7]),reduction="none")
    conditional=reduce(correct,all_events==1)+reduce(injury,all_events==2)
    predicted=local[...,3:6].tanh()
    err=(predicted-truth[None,:,:,1:]).square()
    dense=reduce(err[...,0]+2.*err[...,1])
    geometry=reduce(err[...,2])
    relative=reduce((differences(predicted[...,0])-differences(truth[None,:,:,1])).square())
    soft=truth[:,:,2]
    paired=mate[:,:,2]
    joint=torch.stack(((soft+paired)/2,(soft-paired)/2),2)
    twins=reduce((local[...,8:10].tanh()-joint[None]).square())
    noise=reduce((status[:,:,4:]-level[None]).square())
    loss=outcome+cfg["dense"]*(dense+.5*relative+geometry)
    loss=loss+cfg["conditional"]*(.3*kind+.4*conditional)+cfg["twins"]*(2.*twins+.1*noise)
    stats=torch.stack((loss,outcome,dense,relative,geometry,kind,conditional,twins,noise))
    return loss.sum(),stats.detach().mean(1)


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
    x,d,t,level=measure(model,reader,exact,clean,y,s)
    reader.close()
    loss,values=objective(model.risk(x,d),t,level,info[:,1],t.roll(8,0),config(key))
    loss.backward()
    norm=clip_folds(model.risk)
    if norm.max()<=0 or not values.isfinite().all() or any(p.grad is not None for p in model.experts.parameters()):
        raise ValueError("Invalid risk or generator gradients")
    torch.optim.AdamW(model.risk.parameters(),lr=.0004).step()
    with torch.inference_mode():
        parts=model.proposals(y)
        baseline,forward,_=model.experts.proposals(y)
        torch.testing.assert_close(parts[0],baseline)
        torch.testing.assert_close(parts[1][:,::2],forward)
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
        scores=m.prediction(net(x[cut],d[cut]),config(key))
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
    values,groups,counts=bank(side)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.risk.train().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    for _ in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for idx in batches(groups,gen).cuda():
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
    counts["held_head"]=diagnostics(net.eval(),values,key)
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
