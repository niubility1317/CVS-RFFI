"""Calibrate conditional action outcomes from training-only twin measurements."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import anchor_state as m
import twin_policy_run as old
from anchor_state import ARMS,Recovery,first,group,config,choose
from twin_policy_run import SEED,STEPS,EPOCHS
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from risk_field_run import clip_folds
from fit import export,policy

RUN="20261218-phase1-iq-anchor-state-wisig-lora-m64-r127"
FIELDS=(*old.FIELDS,"status","conditional","anchor_feature","redraw","donor")
evaluate=partial(old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=old.metadata(side,"TWP24")
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                updates=STEPS if key==first(key) else 0,**config(key))


def assemble(side,key):
    base=old.assemble(side,"TWP24")
    model=Recovery(key,b.N[side])
    model.parent=base.parent
    model.natural=base.natural
    model.hard=base.hard
    return model.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side):
    key=ARMS[24]
    model=assemble(side,key).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    _,y,_,_=next(old.batches(side,0))
    parts=model.proposals(y)
    for k in group(key):
        model.key=k
        with torch.inference_mode():
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],
                                       atol=.001,rtol=.001)
    results,_=evaluate(model,group(key),y,ref,exact,side)
    if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
        raise ValueError("Incomplete anchor prediction")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,key,*,seed=SEED,destination=RUN,output_keys=None,definition=metadata,probe=False):
    keys=group(key) if output_keys is None else output_keys
    data,counts=old.bank(side)
    weights=m.prior.class_weights(F.one_hot(data[5],b.CLASSES[side]).float(),data[2][:,1]).cuda()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=m.StatusNet().cuda()
    net.constant.copy_(m.prior_rate(data[1],data[4],data[2][:,1]))
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for _ in range(EPOCHS):
        total=0.
        for ix in old.order(data[2],gen):
            x,obs,info,stable,ctrl,classes,pred=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            clean=F.one_hot(classes,b.CLASSES[side]).float()
            predicted_classes=F.one_hot(pred,b.CLASSES[side]).float()
            loss,stats=m.objective(net(x,ctrl),obs,stable,ctrl,info[:,1],clean,predicted_classes,weights,config(key))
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
            if probe:
                break
        hist.append((total/(1 if probe else 150)).tolist())
        if probe:
            break
    if step!=(1 if probe else STEPS):
        raise ValueError("Incomplete joint fitting")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=assemble(side,key)
    model.head=net.cpu()
    for k in keys:
        dest=b.RUNS/destination/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==keys[0] else 0,seconds=secs if k==keys[0] else 0.))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return smoke(side)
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
