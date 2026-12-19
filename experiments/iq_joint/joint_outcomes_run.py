"""Learn joint action outcomes on the measured source-only packet pairs."""
import sys
import time
from functools import partial
import numpy as np
import torch
import bindings as b
import joint_outcomes as m
import raw_return_run as stored
from torch.nn import functional as F
import margin_transfer_run as old
import packet_diversity_run as fixed
from branch_calibration_run import branch
from joint_outcomes import ARMS,Recovery,choose,config,first,group,N,prediction
from margin_transfer import FOLDS
from margin_transfer_run import (exposures,batches,packet_status,
                                 EPOCHS,SEED,DRAW,REDRAW,STEPS,BATCH)
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from risk_field_run import clip_folds
from motion_field_run import predict_group
from fit import export,policy
from native_detail_run import evaluate as original_evaluate
from common_repair_run import held_group

RUN="20261219-phase1-iq-joint-outcomes-wisig-lora-m32-r138"
FIELDS=("loss","status","gains","harms","alignment","noise","preference","reversal")
evaluate=partial(old.old.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.old.stats,actions=N)


def metadata(side,key):
    spec=fixed.metadata(side,"PDV0")
    path=b.RUNS/fixed.RUN/side/"PDV0"/"final.pt"
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                reader_seed=spec["reader_seed"],seed=SEED,draw_seed=DRAW,redraw=REDRAW,
                epochs=EPOCHS,batch=BATCH,steps=STEPS,updates=STEPS if key==first(key) else 0,
                packets=1200,bank=(b.RUNS/stored.RUN/side).as_posix(),parent="PDV4",
                sources=[*spec["sources"],path.as_posix()],candidates=N+1,simulation=True,
                paired=True,U_label_reads=0,target_reads=0,f_updated=False,
                labelled_identity_updates=0,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def measured(side):
    # Only the original source bank. The fitted RWR heads and stressed variants stay out.
    values,groups,counts,_=stored.bank(side,stored.ARMS[0])
    x,d,target,level,rx,mate=values
    event=target[:,:,0].long()
    if ((event==1).any(1)&(event==2).any(1)).any():
        raise ValueError("One baseline cannot be both right and wrong")
    left,right,_=groups
    if (not torch.equal(rx[left],rx[right]) or not torch.equal(target[right],mate[left])
            or not torch.equal(target[left],mate[right])):
        raise ValueError("Invalid twin pairing")
    counts["flip_pairs"]=int(((signed(event[left])*signed(event[right]))<0).any(1).sum())
    return values,groups,counts


def signed(event):
    return (event==1).long()-(event==2).long()


def preference_loss(wins,event,allowed):
    v=signed(event)
    v=torch.cat((v.new_zeros((len(v),1)),v),1)
    clear=(v[:,:,None]>v[:,None,:])[None]&allowed[:,:,None,None]
    p=wins.clamp_min(1.e-12)
    nll=(p+p.transpose(-1,-2)).log()-p.log()
    return (nll*clear).sum((1,2,3))/clear.sum((1,2,3)).clamp_min(1)


def reversal_loss(wins,event,allowed,pairs):
    # Left and right halves are simultaneous predictions, connected only by the loss.
    u=wins[:,:,1:,0].clamp_min(1.e-9).log()-wins[:,:,0,1:].clamp_min(1.e-9).log()
    a,b0=signed(event[:pairs]),signed(event[pairs:2*pairs])
    mask=(a*b0<0)[None]&(allowed[:,:pairs]&allowed[:,pairs:2*pairs])[:,:,None]
    diff=(u[:,:pairs]-u[:,pairs:2*pairs])*a[None]
    return (F.softplus(1.-diff)*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)


def objective(output,truth,level,rx,cfg,*,pairs=144):
    status,gains,harms,changes,noise,wins=output
    allowed=torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]
    def mean(v,mask=allowed):
        return (v*mask).sum(1)/mask.sum(1).clamp_min(1)
    event=truth[:,:,0].long()
    kind=packet_status(event)
    code=((event>0).long()*(1<<torch.arange(N,device=rx.device))).sum(1)
    def take(logp,labels):
        idx=labels.clamp(0,logp.size(2)-1)[None,:,None].expand(FOLDS,-1,1)
        return -logp.gather(2,idx).squeeze(2)
    weight=torch.where(kind>0,m.BOOST,1.)
    group_nll=mean(take(status.log_softmax(-1),kind)*weight)/mean(weight[None]).clamp_min(1.)
    gain_nll=mean(take(gains,code-1),allowed&(kind==1)[None])
    harm_nll=mean(take(harms,code-1),allowed&(kind==2)[None])
    # Dense frozen-reader targets cover margin, confidence and joint feature distance.
    dense=mean((changes-truth[None,:,:,1:]).square().mean((2,3)))
    signal=mean((noise-level[None]).square().mean(2))
    rank=preference_loss(wins,event,allowed)
    flip=reversal_loss(wins,event,allowed,pairs)
    loss=group_nll+.5*(gain_nll+harm_nll)+dense+.2*signal
    loss=loss+cfg["pairwise"]*rank+cfg["reversal"]*.35*flip
    stats=torch.stack((loss,group_nll,gain_nll,harm_nll,dense,signal,rank,flip))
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
    x,d,level,t,*_=stored.measure(model,reader,exact,clean,y,s,info[:,0])
    reader.close()
    loss,values=objective(model.risk(x,d),t,level,info[:,1],config(key),pairs=8)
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
    values,groups,counts=measured(side)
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
            x,d,truth,level,rx=[v[idx] for v in values[:5]]
            opt.zero_grad(set_to_none=True)
            loss,record=objective(net(x,d),truth,level,rx,config(key))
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
