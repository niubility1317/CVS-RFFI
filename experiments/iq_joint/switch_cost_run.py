"""Reconstruct paired action descriptors for the source-only r123 measurements."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import switch_cost as m
import twin_policy_run as old
from switch_cost import ARMS,Recovery,first,group,config,choose
from twin_policy_run import SHARDS,SEED,STEPS,EPOCHS
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from risk_field_run import clip_folds
from fit import export,policy

RUN="20261218-phase1-iq-switch-cost-wisig-lora-m64-r126"
FIELDS=(*old.FIELDS,"switch_event","switch_gain","switch_cost")
evaluate=partial(old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=old.metadata(side,"TWP24")
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                action_bank=(b.RUNS/RUN/side).as_posix(),
                updates=STEPS if key==first(key) else 0,**config(key))


def assemble(side,key):
    base=old.assemble(side,"TWP24")
    model=Recovery(key,b.N[side])
    model.parent=base.parent
    model.natural=base.natural
    model.hard=base.hard
    return model.eval().requires_grad_(False)


def source(side,i):
    path=b.RUNS/old.RUN/side/f"shard{i}.pt"
    q=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if q["meta"]!=old.metadata(side,"TWP0") or q["index"]!=i:
        raise ValueError("Different intervention bank")
    return q["data"]


@torch.no_grad()
def prepare(side,index,smoke=False):
    original=source(side,index)
    model=assemble(side,ARMS[24]).cuda()
    rows=[]
    count=0
    for _,y,_,info in old.batches(side,index):
        sl=slice(count,count+len(y))
        if not torch.equal(original[2][sl],info.cpu()):
            raise ValueError("Changed observation, source or order")
        z,opt,x=model.prepare(y)
        if not torch.equal(opt[2].cpu(),original[4][sl]):
            raise ValueError("Changed baseline intervention")
        desc=m.describe(y,z,opt)
        if not torch.isfinite(desc).all():
            raise FloatingPointError("Invalid IQ differences")
        if smoke:
            torch.testing.assert_close(original[0][sl].cuda(),x,rtol=.001,atol=.001)
            ref,exact,_=b.get_reader(side)
            guard=FrozenStudy("FG04")
            guard.begin_reader(ref)
            parts=model.proposals(y)
            for key in group(ARMS[24]):
                model.key=key
                with torch.inference_mode():
                    torch.testing.assert_close(model(y[:1]),choose(key,*parts)[0][:1],
                                               atol=.001,rtol=.001)
            results,_=evaluate(model,group(ARMS[24]),y,ref,exact,side)
            if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
                raise ValueError("Incomplete switch prediction")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append(desc.cpu())
        count+=len(y)
        if count==len(y) or count%1110==0:
            print("ACTION_DESC",side,index,count,flush=True)
    if count!=5550:
        raise ValueError("Incomplete descriptor bank")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),info=original[2],
                        features=torch.cat(rows)),f)


def bank(side):
    data,counts=old.bank(side)
    desc=[]
    for i in range(SHARDS):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
        if (q["meta"]!=metadata(side,ARMS[0]) or q["index"]!=i or
                not torch.equal(q["info"],data[2][5550*i:5550*(i+1)]) or
                q["features"].shape!=(5550,m.N,m.D)):
            raise ValueError("Different side, model or descriptor order")
        desc.append(q["features"])
    return [*data,torch.cat(desc)],counts


def fit(side,key):
    keys=group(key)
    data,counts=bank(side)
    weights=m.prior.class_weights(F.one_hot(data[5],b.CLASSES[side]).float(),data[2][:,1]).cuda()
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=m.SwitchSurface(config(key)["geometry"]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for _ in range(EPOCHS):
        total=0.
        for ix in old.order(data[2],gen):
            x,obs,info,stable,ctrl,classes,pred,features=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            clean=F.one_hot(classes,b.CLASSES[side]).float()
            predicted_classes=F.one_hot(pred,b.CLASSES[side]).float()
            loss,stats=m.objective(net(x,features,ctrl),obs,stable,ctrl,info[:,1],clean,predicted_classes,weights,config(key))
            if not stats.isfinite().all():
                raise FloatingPointError("Nonfinite twin loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=stats
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,key,step,stats.tolist(),round(time.monotonic()-start,2),flush=True)
        hist.append((total/150).tolist())
    if step!=STEPS:
        raise ValueError("Incomplete joint fitting")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=assemble(side,key)
    model.head=net.cpu()
    for k in keys:
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==keys[0] else 0,seconds=secs if k==keys[0] else 0.))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=old.old.native.stats,
                      held_evaluator=partial(old.old.native.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
