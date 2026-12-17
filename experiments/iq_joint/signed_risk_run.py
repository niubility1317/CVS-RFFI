"""Matched gains from frozen actions. Calibration uses disjoint packets for diagnostics."""
import sys
import time
from functools import partial
import torch
import bindings as b
import action_value_run as old
from signed_risk import (ARMS,first,group,config,Risk,Recovery,objective,probabilities,
                         adjust,calibrator,decision,choose,FOLDS)
from sample_field_run import paired_order
from risk_field_run import clip_folds
from frozen_guide_run import FrozenStudy
from fit import policy,export
from motion_field_run import predict_group

RUN="20261218-phase1-iq-signed-risk-wisig-lora-m32-r100"


def metadata(side,key):
    lead=first(key)
    meta=old.metadata(side,"AVP12")
    del meta["kind"],meta["rule"]
    return dict(meta,stage=key,origin=lead,shared_prediction=lead,**config(key),
                updates=old.UPDATES if key==lead else 0)


def signed_events(t):
    return (t[...,0]==1).float()-(t[...,0]==2).float()


def disjoint_curves(scores,truth,partition,packet):
    if len(packet.unique())!=len(torch.unique(torch.stack((packet,partition),1),dim=0)):
        raise ValueError("Repeated packet crossed calibration halves")
    corrected=torch.empty_like(scores)
    for i in (0,1):
        use=partition==i
        table=calibrator(scores[~use],truth[~use])
        corrected[use]=adjust(scores[None,use],table[None])[0]
    return calibrated_table(scores,truth),corrected


def calibrated_table(scores,truth):
    table=calibrator(scores,truth)
    if not table.isfinite().all():
        raise FloatingPointError("Invalid calibration")
    return table


@torch.no_grad()
def calibrate(net,banks):
    items=[]
    for i,(x,t,info,prior) in enumerate(banks):
        chunks=[]
        for pos in range(0,len(x),500):
            sl=slice(pos,pos+500)
            held=info[sl,1].cuda()
            out=net(x[sl].cuda())[held,torch.arange(len(held),device="cuda")]
            fix,harm=probabilities(out,net.factor)
            chunks.append((fix-harm).cpu())
        items.append((torch.cat(chunks),signed_events(t),info,prior,
                      torch.full_like(info[:,0],i%2)))
    scores,truth,info,prior,partition=[torch.cat(v) for v in zip(*items,strict=True)]
    rows=[]
    for fold in range(FOLDS):
        use=info[:,1]==fold
        s,t=scores[use],truth[use]
        packet,_,_,scene=info[use].unbind(1)
        table,corrected=disjoint_curves(s,t,partition[use],packet)
        net.knots[fold].copy_(table)
        for method,effect in (("raw",s),("calibrated",corrected)):
            selected=decision(effect[None],False)
            outcome=(selected*t).sum(1)
            expected=(selected*effect).sum(1)
            for level in range(-1,6):
                m=scene==level
                rows.append(dict(rx=fold,scene=level,method=method,n=int(m.sum()),
                      prior=int(prior[use][m].sum()),available=int((t[m]>0).any(1).sum()),
                      active=int(selected[m].sum()),reverse=int(selected[m,::4].sum()),
                      expected=float(expected[m].double().sum()),fix=int((outcome[m]>0).sum()),
                      harm=int((outcome[m]<0).sum())))
    return rows


@torch.no_grad()
def smoke(side):
    banks,_=old.bank(side)
    lib=old.assemble(side).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    _,y,_,_,_=next(old.old.pool.source_batches(side,0,sampler=old.fresh,draw=old.DRAW))
    _,_,features=lib(y)
    torch.testing.assert_close(features,banks[0][0][:len(y)].cuda(),atol=.001,rtol=.001)
    y=y[:6]
    for key in ARMS[::4]:
        model=Recovery(key,b.N[side])
        model.library=lib
        model=model.eval().requires_grad_(False).cuda()
        x,t,info,prior=banks[0]
        f,h=probabilities(model.head(x[:200].cuda()),model.head.factor)
        model.head.knots.copy_(torch.stack([calibrator(a.cpu(),signed_events(t[:200])) for a in f-h]))
        results=model.proposals(y)
        if not all(t.isfinite().all() for t in results):
            raise FloatingPointError("Invalid calibration smoke")
        for name in group(key):
            model.key=name
            full=choose(name,*results)[0]
            torch.testing.assert_close(model(y[:1]),full[:1],atol=.001,rtol=.001)
            if not b.forward(ref,exact(full),side)[0].isfinite().all():
                raise ValueError("Invalid frozen scores")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,lead,*,seed=old.SEED,run_id=RUN,definition=metadata,suffix=""):
    banks,counts=old.bank(side)
    cfg=config(lead)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=Risk(lead).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,old.UPDATES,eta_min=.00001)
    steps=0
    history=[]
    start=time.monotonic()
    for _ in range(6):
        totals=0.
        for j in torch.randperm(old.SHARDS,generator=gen).tolist():
            x,t,info,prior=banks[j]
            for ix in paired_order(info,gen):
                opt.zero_grad(set_to_none=True)
                loss,parts=objective(net(x[ix].cuda()),t[ix].cuda(),prior[ix].cuda(),info[ix,1].cuda(),cfg)
                if not loss.isfinite():
                    raise FloatingPointError("Invalid risk objective")
                loss.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                totals+=parts
                steps+=1
                if steps in (1,10) or steps%400==0:
                    print("FIT",side,lead+suffix,steps,parts.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((totals/800).tolist())
    if steps!=old.UPDATES:
        raise ValueError("Wrong update budget")
    net.eval()
    stats=calibrate(net,banks)
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=Recovery(lead,b.N[side])
    model.library=old.assemble(side)
    model.head=net.cpu()
    for rule in group(lead):
        key=rule+suffix
        dest=b.RUNS/run_id/side/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),
               seconds=elapsed if rule==lead else 0.,peak_MiB=peak if rule==lead else 0))
        print("FROZEN",side,key,flush=True)
    b.save(b.RUNS/run_id/side/(lead+suffix)/"receiver.json",stats)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return smoke(side)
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
               evaluator=partial(old.evaluate,selector=choose),summarize=old.stats,
               held_evaluator=partial(old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
