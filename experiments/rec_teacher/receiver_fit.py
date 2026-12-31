"""Fit the same periodic update leaving out a full acquisition receiver in each fold."""
import time
import numpy as np
import torch

from common import METRIC,REFIT,FIELD_RUN,BATCHES,CYCLE,RUN,SIDE,SEEDS,check,read,reader_api,save,source
from inherited import PARENTS,foundation
from train import batches,checked,guidance,stream,pair_info
from choice_fit import dump,peak
from periodic import Field, SEED, objective, stages
from periodic_fit import create
from receiver import (ARMS,FITS,FOLDS,COMBINATIONS,RECEIVERS,ROOT,Portfolio,outputs,
                      omitted,members,check_state,load)

COUNT=BATCHES[SIDE]
MICRO=40 if SIDE=="wisig" else 10


def keep_batch(cpu,arm):
    # A row is one physical record. Its clean reference and all three draws move together.
    y,x,inverse,tx,rx,_,extra,which=cpu
    skip=omitted(arm)
    use=torch.arange(len(x)) if skip is None else torch.where(rx!=skip)[0]
    check(len(use)>0,"empty receiver fold")
    idx=inverse.view(40,3)[use].flatten()
    counts=torch.bincount(rx[use],minlength=5)
    labeled=torch.bincount(rx[use][tx[use]>=0],minlength=5)
    return y[idx],x[use],extra[use],which[use],counts,labeled


def update(api,base,guide,net,opt,cpu,arm,step):
    y,x,extra,which,counts,labeled=keep_batch(cpu,arm)
    pairs=int((extra==0).sum())
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,extra,which=[v.cuda(non_blocking=True) for v in (y,x,extra,which)]
    y=y.reshape(len(x),3,-1)
    b.record()
    fraction=step/(6*COUNT)
    opt.param_groups[0]["lr"]=.00001+.00017*(1.+np.cos(np.pi*fraction))
    opt.zero_grad(set_to_none=True)
    values=[]
    for i in range(0,len(x),MICRO):
        sl=slice(i,i+MICRO)
        inp=torch.cat((x[sl,None],y[sl]),1).flatten(0,1)
        data=stages(api,base,inp)
        loss,items=objective(net,data,x[sl],extra[sl],which[sl],guide,fraction)
        weight=len(x[sl])/len(x)
        (loss*weight).backward()
        values.append(weight*items)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    c.record()
    return torch.stack(values).sum(0),(a,b,c),pairs,counts,labeled


def smoke():
    from choice_eval import shared_batch
    from choice_fit import MICRO as PREDICT
    y,t=next(batches(SIDE,"ALL",0))
    cpu=checked(SIDE,y,t)+pair_info(t)
    api=reader_api(SIDE)
    base=foundation(SIDE,"cuda")
    guide,_=guidance(api,SIDE)
    net,opt=create("PEER")
    sample=torch.cat((cpu[0],cpu[0]))[:PREDICT].cuda()
    with torch.no_grad():
        parts=stages(api,base,sample[:4])
        check(torch.allclose(base(sample[:4]),parts[-1],atol=5.e-5,rtol=5.e-5)
              and torch.count_nonzero(net(parts))==0,"initial correction")
    for a in FOLDS:
        _,_,_,_,c,l=keep_batch(cpu,a)
        check(c[omitted(a)]==l[omitted(a)]==0,"omission failed")
    loss,_,count,_,_=update(api,base,guide,net,opt,cpu,"FULL",1000)
    check(torch.isfinite(loss).all(),"training failure")
    with torch.no_grad():
        fields={a:net if a=="FULL" else Field("PEER").cuda().eval() for a in FITS}
        port=Portfolio(api,base,fields)
        models=list(api.paper.readers(SIDE))
        check(tuple(m[0] for m in models)==SEEDS,"reader seeds")
        pred,_=shared_batch(api,models,port,outputs(),sample)
        check(pred.shape==(len(sample),1+len(ARMS),3) and torch.isfinite(port.single("LOCAL",sample[:1])).all(),
              "prediction shape")
    save(ROOT/"smoke.json",dict(side=SIDE,run=RUN,query_reads=0,peak_mib=peak(),noise_pairs=count,loss=loss.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def fit(arm):
    skip=omitted(arm)
    folder=ROOT/arm
    folder.mkdir()
    batches(SIDE,"ALL",0)
    api=reader_api(SIDE)
    base=foundation(SIDE,"cuda")
    guide,_=guidance(api,SIDE)
    if REFIT:
        from refit_fit import initialize,update as advance,freeze
        field,opt=initialize(arm,guide)
    else:
        field,opt=create("PEER")
        advance=update
    size=sum(p.numel() for p in field.parameters())
    total=COUNT*6
    cfg=dict(side=SIDE,arm=arm,fit=[arm],run=RUN,cycle=CYCLE,trainable=size,seed=SEED,
             parent=str(PARENTS[SIDE]/"final.pt"),bank=str(source(SIDE,"ALL")),total_steps=total,
             micro=MICRO,reader=SEEDS[0 if SIDE=="wisig" else 1],precision="FP32",start_step=0,
             excluded_rx=None if skip is None else RECEIVERS[skip],receiver_order=RECEIVERS,
             u_tx_reads=0,query_reads=0)
    if REFIT:
        cfg.update(field_run=FIELD_RUN)
    if METRIC:
        cfg.update(support=guide.support.info,method="metric",guide_view="five-shot L across acquisition receivers")
    save(folder/"config.json",cfg)
    step=pairs=0
    stats=np.zeros(4)
    counts=torch.zeros(5,dtype=torch.int64)
    labeled=torch.zeros_like(counts)
    start=time.perf_counter()
    timers=[]
    for visit in range(6):
        for j,cpu,decode,wait in stream(SIDE,"ALL",visit,0):
            step+=1
            values,events,n,seen,seen_l=advance(api,base,guide,field,opt,cpu,arm,step)
            timers.append(events)
            pairs+=n
            counts+=seen
            labeled+=seen_l
            stats[:2]+=[decode,wait]
            if step in (1,10,40) or step%100==0 or j+1==COUNT:
                torch.cuda.synchronize()
                stats[2:]+=np.sum([[a.elapsed_time(b),b.elapsed_time(c)] for a,b,c in timers],0)*.001
                timers.clear()
                elapsed=time.perf_counter()-start
                tmp=folder/"progress.tmp"
                save(tmp,dict(step=step,total=total,visit=visit,batch=j+1,noise_pairs=pairs,
                              peak_mib=peak(),seconds=elapsed,decode_wait_h2d_train_s=stats.tolist(),
                              physical_counts=counts.tolist(),labeled_counts=labeled.tolist(),loss=values.tolist()))
                tmp.replace(folder/"progress.json")
                print("FIT",step,total,round(elapsed,2),peak(),pairs,counts.tolist(),values.tolist(),flush=True)
            if step%500==0 or j+1==COUNT:
                tmp=folder/"resume.tmp"
                dump(tmp,dict(step=step,field=field.state_dict(),optimizer=opt.state_dict(),noise_pairs=pairs,
                              physical_counts=counts,labeled_counts=labeled))
                tmp.replace(folder/"resume.pt")
        expected=[0 if k==skip else COUNT*8*(visit+1) for k in range(5)]
        check(counts.tolist()==expected and (labeled*10).tolist()==expected,"receiver exposure mismatch")
    if REFIT:
        freeze(arm,field,cfg,counts,labeled,pairs,time.perf_counter()-start,stats)
        return
    state=dict(side=SIDE,run=RUN,arm=arm,parent=cfg["parent"],cycle=CYCLE,step=step,
               fields={arm:field.state_dict()},physical_counts={arm:counts.tolist()})
    check_state(state,arm)
    dump(folder/"teacher.pt",state)
    save(folder/"frozen.json",dict(step=step,source=cfg,cycle=CYCLE,noise_pairs=pairs,query_reads=0,
         params=size+559019,seconds=time.perf_counter()-start,peak_mib=peak(),physical_counts=counts.tolist(),
         observations=int(counts.sum())*3,labeled_counts=labeled.tolist(),decode_wait_h2d_train_s=stats.tolist()))


def validate_all():
    from choice_validate import validate
    parts={k:torch.load(ROOT/k/"teacher.pt",map_location="cpu",weights_only=True) for k in FOLDS}
    costs={k:read(ROOT/k/"frozen.json") for k in FOLDS}
    for k,d in parts.items():
        check_state(d,k)
    for arm in COMBINATIONS:
        dest=ROOT/arm
        dest.mkdir()
        state=dict(side=SIDE,run=RUN,arm=arm,parent=str(PARENTS[SIDE]/"final.pt"),cycle=CYCLE,step=6*COUNT,
                   fields={k:parts[k]["fields"][k] for k in members(arm)},
                   physical_counts={k:parts[k]["physical_counts"][k] for k in members(arm)})
        check_state(state,arm)
        dump(dest/"teacher.pt",state)
        cfg=dict(costs["XA"]["source"],arm=arm,fit=list(FOLDS),trainable=0,excluded_rx=None)
        save(dest/"config.json",cfg)
        save(dest/"frozen.json",dict(source=cfg,cycle=CYCLE,query_reads=0,step=6*COUNT,
             params=559019+sum(v["params"]-559019 for v in costs.values()),
             seconds=sum(v["seconds"] for v in costs.values()),peak_mib=max(v["peak_mib"] for v in costs.values()),
             observations=sum(v["observations"] for v in costs.values()),
             decode_wait_h2d_train_s=np.sum([v["decode_wait_h2d_train_s"] for v in costs.values()],0).tolist()))
    api=reader_api(SIDE)
    port=load(api)
    _,port.exact=guidance(api,SIDE)
    validate(port,outputs())
