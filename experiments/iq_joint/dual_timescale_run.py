"""Cross-fit means and innovation targets on independent noise of the same U channel."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import dual_timescale as m
import dynamic_replay_run as replay
import joint_outcomes_run as stable
import raw_return_run as stored
from dynamic_replay_run import (fixed,branch,exposures,old,packet_status,batches,FOLDS,
                                EPOCHS,SEED,DRAW,REDRAW,STEPS,BATCH,measured)
from dual_timescale import ARMS,Recovery,choose,config,first,group,N,prediction
from risk_field_run import clip_folds
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate

RUN="20261219-phase1-iq-dual-timescale-wisig-lora-m48-r140"
FIELDS=stable.FIELDS+("stable_mass","variance","current_mass","sequence")
evaluate=partial(old.old.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.old.stats,actions=N)


def metadata(side,key):
    return dict(replay.metadata(side,"DYN0"),stage=key,origin=first(key),shared_prediction=first(key),
                updates=STEPS if key==first(key) else 0,opposite_draws=15,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def crossed(confidence,sequence):
    # [epochs, twins, packet-channel slots, actions]. No statistic includes the input half.
    if confidence.shape!=sequence.shape or confidence.shape[:2]!=(15,2):
        raise ValueError("Expected fifteen independent twin draws")
    positive=confidence.clamp_min(0.).mean(0)
    negative=(-confidence).clamp_min(0.).mean(0)
    variance=confidence.var(0,unbiased=False)
    return torch.stack((positive,negative,variance,sequence.mean(0)),3).flip(0)


def teachers(side,ids):
    parts=[]
    for shard in range(stored.SHARDS):
        conf=[]
        feature=[]
        for block in range(replay.SHARDS//stored.SHARDS):
            index=shard+block*stored.SHARDS
            root=b.RUNS/replay.RUN/side/f"shard{index}.pt"
            q=torch.load(str(root),map_location="cpu",mmap=True,weights_only=True)
            if (q["index"]!=index or q["meta"]!=replay.metadata(side,"DYN0") or
                    not torch.equal(q["ids"],ids[shard*2700:(shard+1)*2700])):
                raise ValueError("Mismatched source channel or side")
            for _,_,t,_,extra in q["rows"]:
                conf.append(t[:,:,:,2].contiguous())
                feature.append(extra[:,:,:,32].contiguous())
        parts.append(crossed(torch.stack(conf),torch.stack(feature)))
    result=torch.cat(parts,1).flatten(0,1)
    if result.shape!=(43200,N,4) or not result.isfinite().all():
        raise ValueError("Invalid cross-fitted targets")
    return result


def epoch_data(side,ids,base,reference,epoch):
    if epoch==0:
        return base+[None],dict(unique=43200,retained=0,redrawn=0,slots=21600)
    x,d,t,level,extra=replay.refreshed(side,ids,epoch)
    features=[torch.cat((v.flatten(0,1),orig[43200:])) for v,orig in zip(
                  (x,d,t,level),base[:4],strict=True)]
    aux=torch.cat((reference,extra.flatten(0,1)[:,:,32:33]),2)
    return [*features,base[4],aux],dict(unique=43200,retained=0,redrawn=43200,slots=21600)


def targets(t,aux,cfg):
    pos,neg,var,seqmean,seq=aux.unbind(-1)
    soft=t[:,:,2]
    if cfg["center"]:
        soft=.5*(soft-(pos-neg))
        seq=.5*(seq-seqmean)
    return pos,neg,var,soft,seq


def losses(output,t,rx,cfg,aux):
    logits,current,seq=output[:3]
    n=len(aux)
    allowed=torch.arange(FOLDS,device=t.device)[:,None]!=rx[None,:n]
    def mean(v):
        return (v.mean(2)*allowed).sum(1)/allowed.sum(1).clamp_min(1)
    def distribution(raw,pos,neg):
        mass=torch.stack(((1.-pos-neg).clamp_min(0.),m.BOOST*pos,m.BOOST*neg),2)
        return mean(-(mass[None]*raw.log_softmax(-1)).sum(3))
    pos,neg,var,diff,teacher=targets(t[:n],aux,cfg)
    smooth=distribution(logits[:,:n,:,:3],pos,neg)
    spread=mean(F.binary_cross_entropy_with_logits(logits[:,:n,:,3],var[None].expand(FOLDS,-1,-1),reduction="none"))
    transient=distribution(current[:,:n],diff.clamp_min(0.),(-diff).clamp_min(0.))
    identity=mean((seq[:,:n]-teacher[None]).square())
    value=cfg['stable']*(smooth+.5*spread)+cfg['instant']*transient+cfg['sequence']*2.*identity
    return value.sum(),torch.stack((smooth,spread,transient,identity)).detach().mean(1)


def objective(net,x,d,t,level,rx,cfg,aux):
    if aux is None:
        loss,record=stable.objective(net.base(x,d),t,level,rx,cfg)
        return loss,torch.cat((record,record.new_zeros(4)))
    out=net(x,d)
    loss,record=stable.objective(out[3:],t,level,rx,cfg,pairs=len(aux)//2)
    branch,values=losses(out,t,rx,cfg,aux)
    record[0]+=branch.detach()/FOLDS
    return loss+branch,torch.cat((record,values))


def smoke(side):
    key=ARMS[20]
    model=assemble(side,key).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    stream=exposures(side,0)
    left,right=next(stream),next(stream)
    if not torch.equal(left[0],right[0]) or not torch.equal(left[2],right[2]):
        raise ValueError("Mismatched live noise pair")
    clean,y,s,info=[torch.cat((a[:8],q[:8])) for a,q in zip(left,right,strict=True)]
    with torch.no_grad():
        x,d,t,level,extra=replay.measure(model,reader,exact,y,s,model.parent(s),replay.teacher(reader,exact,clean))
    reader.close()
    ids=torch.cat([replay.source(side,j)[1] for j in range(stored.SHARDS)])
    index={int(code):i for i,code in enumerate((ids[:,0]*37+ids[:,2]).tolist())}
    slots=[index[int(pid)*37+int(code)%18]+21600*(int(code)//18)
           for pid,_,code,_ in info.tolist()]
    aux=torch.cat((teachers(side,ids)[slots].cuda(),extra[:,:,32:33]),2)
    loss,values=objective(model.risk,x,d,t,level,info[:,1],config(key),aux)
    loss.backward()
    norm=clip_folds(model.risk)
    if (norm.max()<=0 or model.risk.steady[0].weight.grad.norm()<=0 or model.risk.feature.weight.grad.norm()<=0
            or not values.isfinite().all() or any(p.grad is not None for p in model.parent.parameters())):
        raise ValueError("Incorrect branch, frozen parent or gradients")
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
    base,ids,counts=replay.original(side)
    reference=teachers(side,ids)
    cfg=config(key)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.risk.train().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    order=torch.Generator().manual_seed(SEED)
    groups=(torch.arange(21600),torch.arange(21600,43200),torch.arange(43200,44400))
    history=[]
    draws=[]
    steps=0
    for epoch in range(EPOCHS):
        values,draw=epoch_data(side,ids,base,reference,epoch)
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
            loss,record=objective(net,*[v[idx] for v in tensors],cfg,aux)
            if not record.isfinite().all():
                raise FloatingPointError("Invalid training loss")
            loss.backward()
            clip_folds(net if extra is not None else net.base)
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
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               auxiliary=0,
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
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
