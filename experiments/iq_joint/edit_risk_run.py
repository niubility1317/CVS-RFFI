"""Measure counterfactual signed edits on paired training U only. Freeze before scoring."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import edit_risk as m
import detail_residual_run as prev
from edit_risk import ARMS,Recovery,choose,config,first,group,N,FOLDS
from fingerprint_preserve import FrozenReadout,margin,SEQ,PA
from frozen_guide_run import FrozenStudy
from risk_field_run import clip_folds
from motion_field_run import predict_group
from fit import export,load,policy
from predict import decide
from native_detail_run import evaluate as original_evaluate
from common_repair_run import held_group

RUN="20261219-phase1-iq-edit-risk-wisig-lora-m32-r133"
SHARDS=prev.SHARDS
EPOCHS=16
SEED=2026123231
BATCH=152
STEPS=150*EPOCHS
FIELDS=("loss","flips","margin","harm","layers","twins","noise")


def metadata(side,key):
    base=prev.metadata(side,"LDR12")
    checkpoint=b.RUNS/prev.RUN/side/"LDR12"/"final.pt"
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,epochs=EPOCHS,steps=STEPS,batch=BATCH,
                updates=STEPS if key==first(key) else 0,bank=(b.RUNS/RUN/side).as_posix(),
                parent_bank=base["bank"],sources=[*base["sources"],checkpoint.as_posix()],
                guide=True,simulation=config(key)["paired"],candidates=N+1,**config(key))


def assemble(side,key):
    base=b.RUNS/prev.RUN/side/"LDR12"
    meta=b.read(base/"frozen.json")
    if any(meta[k]!=v for k,v in prev.metadata(side,"LDR12").items()):
        raise ValueError("Wrong source, reader, checkpoint or side")
    if meta["updates"]!=2280 or any(meta[t] for t in ("target_reads","U_label_reads","f_updated")):
        raise ValueError("Incompatible parent")
    model=Recovery(key,b.N[side])
    load(base/"final.pt",model.detail).eval().requires_grad_(False)
    return model


def source(side,index):
    path=b.RUNS/prev.RUN/side/f"shard{index}.pt"
    shard=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if shard["index"]!=index or shard["meta"]!=prev.metadata(side,"LDR0"):
        raise ValueError("Mixed source bank")
    prev.twins(shard["info"])
    return shard["info"],shard["data"]


def targets(logits,features,teacher,clean):
    # Index zero is the PDV4 waveform. Clean logits are same-side pseudo-reference only.
    label=teacher.argmax(1)
    win=logits.argmax(2)==label[:,None]
    correct=win[:,:1]
    event=(win&~correct).long()+2*(~win&correct).long()
    signed=margin(logits.flatten(0,1),label.repeat_interleave(N+1)).view(len(label),N+1)
    gain=(signed-signed[:,:1]).tanh()
    # Compare the original winner with the strongest competitor after this edit.
    anchor=logits[:,0].argmax(1)
    boundary=margin(logits.flatten(0,1),anchor.repeat_interleave(N+1)).view_as(signed)
    risk=(boundary[:,:1]-boundary).clamp(0.,1.)*correct*torch.exp(-boundary[:,:1]/2.)
    dist=1.-F.cosine_similarity(features,clean[:,None],dim=-1).mean(2)
    aligned=((dist[:,:1]-dist)/(.01+dist[:,:1])).tanh()
    return torch.cat((event.float()[:,:,None],gain[:,:,None],risk[:,:,None],aligned),2)[:,1:]


@torch.no_grad()
def measure(net,reader,exact,items):
    y,a,c,_,ratio,teacher,_,clean,_,primary,_=items
    d,h=net.detail.editor(y,a,c)
    x=m.descriptors(y,a,c,d,h)
    waves=torch.cat((a[:,None],a[:,None]+m.directions(a,d)),1)
    logits=[]
    layers=[]
    for z in waves.flatten(0,1).split(72):
        out=reader(exact(z))
        logits.append(out[0])
        layers.append(out[2][:,:,[SEQ,PA]])
    logits=torch.cat(logits).reshape(len(a),N+1,-1)
    feats=torch.cat(layers).reshape(len(a),N+1,-1,2,160)
    truth=targets(logits,feats,teacher,clean[:,:,[0,2]])
    return x,truth,ratio,(primary.argmax(1)!=logits[:,0].argmax(1)).long()


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    info,data=source(side,index)
    records=[]
    for i in range(0,len(info),30):
        values=measure(model,reader,exact,[v[i:i+30].cuda() for v in data])
        records.append([v.cpu() for v in values])
        if i==0 or (i+30)%570==0:
            print("INTERVENTIONS",side,index,i+30,flush=True)
    reader.close()
    guard.end_reader(ref)
    records=[torch.cat(v) for v in zip(*records,strict=True)]
    if not all(t.isfinite().all() for t in records):
        raise FloatingPointError("Invalid source intervention")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),info=info,data=records),f)


def bank(side):
    parts=[]
    offsets=[]
    for i in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong measurement")
        info=q["info"]
        left,right,clean=prev.twins(info)
        match=torch.arange(len(info))
        match[left],match[right]=right,left
        parts.append((*q["data"],info,match+i*len(info)))
        offsets.append((left+i*len(info),right+i*len(info),clean+i*len(info)))
    x,target,level,delta,info,mate=[torch.cat(v) for v in zip(*parts,strict=True)]
    ids,rx,code,scene=info.unbind(1)
    if (len(ids)!=22800 or ids.unique().numel()!=1200 or ids.min()<b.ROLES[side][0] or
            torch.bincount(rx).tolist()!=[4560]*5 or not torch.equal(rx,rx[mate]) or
            torch.bincount(scene+1).tolist()!=[1200,2400,2400,4800,2400,2400,7200]):
        raise ValueError("Invalid receiver or paired measurements")
    groups=sorted_indices(offsets)
    events=target[code<36,:,0]
    counts=dict(U=dict(packets=1200,unique=21600,noise_pairs=10800,clean=1200*EPOCHS,
                        corrupt=21600*EPOCHS,scenes=torch.bincount(scene+1).tolist()[1:]),
                possible_fix=int((events==1).any(1).sum()),possible_harm=int((events==2).any(1).sum()),
                by_action_fix=(events==1).sum(0).tolist(),by_action_harm=(events==2).sum(0).tolist(),
                recomputed_difference=int(delta.sum()))
    return [v.cuda() for v in (x,target,level,rx,target[mate])],groups,counts


def sorted_indices(offsets):
    return [torch.cat(items) for items in zip(*offsets,strict=True)]


def batches(groups,gen):
    left,right,clean=groups
    order=torch.randperm(len(left),generator=gen).view(150,72)
    single=clean[torch.randperm(len(clean),generator=gen)].view(150,8)
    return torch.cat((left[order],right[order],single),1)


def objective(raw,truth,level,rx,paired,cfg):
    pred,noise=raw
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def avg(t):
        return (t.flatten(2).mean(2)*mask).sum(1)/mask.sum(1).clamp_min(1.)
    event=truth[:,:,0].long()[None].expand(FOLDS,-1,-1)
    ce=-pred[...,:3].log_softmax(3).gather(3,event[...,None]).squeeze(3)
    flips=avg(ce*torch.where(event>0,m.BOOST,1.))
    margin_loss=avg((pred[...,3].tanh()-truth[None,:,:,1]).square())
    harm=avg((pred[...,4].sigmoid()-truth[None,:,:,2]).square())
    layers=avg((pred[...,5:7].tanh()-truth[None,:,:,3:5]).square())
    gain=(truth[:,:,1]-truth[:,:,2]).clamp(-1.,1.)
    other=(paired[:,:,1]-paired[:,:,2]).clamp(-1.,1.)
    two=torch.stack(((gain+other)/2,(gain-other)/2),2)
    twins=avg((pred[...,7:9].tanh()-two[None]).square())
    measure=avg((noise-level[None]).square())
    loss=flips+cfg["margins"]*(margin_loss+2.*harm)+cfg["features"]*4.*layers
    loss=loss+cfg["paired"]*(twins+.1*measure)
    return loss.sum(),torch.stack((loss,flips,margin_loss,harm,layers,twins,measure)).detach().mean(1)

@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side,*,selector=m.select,actions=N,absolute=False):
    # Deduplicate only identical packet/action pairs, never distinct observations.
    a,edits,scores=net.proposals(y)
    if not scores.isfinite().all() or not edits.isfinite().all() or not a.isfinite().all():
        raise FloatingPointError("Invalid edit batch")
    raw=decide(ref,exact(y),side)
    selection=torch.stack([selector(k,scores) for k in keys])
    codes=selection+torch.arange(len(y),device=y.device)[None]*(actions+1)
    flat,inverse=codes.flatten().unique(return_inverse=True)
    row,idx=flat//(actions+1),flat%(actions+1)
    picked=edits[row,(idx-1).clamp_min(0)]
    z=torch.where(idx[:,None]>0,picked if absolute else a[row]+picked,a[row])
    restored=torch.cat([decide(ref,exact(t),side) for t in z.split(64 if side=="lora" else 256)])
    change=(z-y[row]).abs().square().mean(1).sqrt()/m.rms(y[row]).flatten()
    size=(z-a[row]).abs().square().mean(1).sqrt()/m.rms(a[row]).flatten()
    records=[]
    activity=[]
    for inv in inverse.reshape_as(codes):
        audit=torch.stack((size[inv],idx[inv].float()),1)
        result=torch.stack((raw,restored[inv],change[inv]),1)
        records.append(np.asarray(result.cpu().tolist(),dtype=np.float32))
        activity.append(audit)
    return records,activity


def stats(values,*,actions=N):
    size,which=torch.cat(values).unbind(1)
    return dict(n=len(which),active=int((which>0).sum()),above=int((size>.012).sum()),
                median=float(size.median()),p95=float(torch.quantile(size,.95)),
                **{f"action{i}":int((which==i).sum()) for i in range(actions+1)})


def smoke(side):
    key=ARMS[12]
    model=assemble(side,key).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    info,data=source(side,0)
    left,right,_=prev.twins(info)
    ix=torch.cat((left[:8],right[:8]))
    vals=[v[ix].cuda() for v in data]
    x,t,level,_=measure(model,reader,exact,vals)
    reader.close()
    loss,stats0=objective(model.risk(x),t,level,info[ix,1].cuda(),t.roll(8,0),config(key))
    loss.backward()
    norm=clip_folds(model.risk)
    if norm.max()<=0 or not stats0.isfinite().all() or any(p.grad is not None for p in model.detail.parameters()):
        raise ValueError("Invalid gradients")
    torch.optim.AdamW(model.risk.parameters(),lr=.0004).step()
    y=vals[0]
    with torch.inference_mode():
        parts=model.proposals(y)
        torch.testing.assert_close(parts[0],vals[1],atol=.001,rtol=.001)
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
    results,_=evaluate(model,group(key),y,ref,exact,side)
    ordinary,_=original_evaluate(model,group(key),y,ref,exact,side,selector=choose)
    for actual,expected in zip(results,ordinary,strict=True):
        np.testing.assert_allclose(actual,expected,rtol=.00001,atol=.00001)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,stats0.tolist(),flush=True)


@torch.no_grad()
def diagnostics(net,values,key):
    x,t,_,rx,_=values
    rows={k:[] for k in group(key)}
    for start in range(0,len(x),512):
        cut=slice(start,start+512)
        scores=m.prediction(net(x[cut])[0],config(key))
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
            x,truth,level,rx,mate=[v[idx] for v in values]
            opt.zero_grad(set_to_none=True)
            loss,record=objective(net(x),truth,level,rx,mate,config(key))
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
