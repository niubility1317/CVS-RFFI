"""One isolated field fit per training arm, followed by fixed analytic combinations."""
import math
import os
import time
import numpy as np
import torch

from common import (BATCHES,CYCLE,RUN,SIDE,SEEDS,check,read,reader_api,save,source)
from inherited import PARENTS,foundation
from periodic import (ARMS,FITS,SOURCE,ROOT,Field,Portfolio,SEED,load,objective,outputs,stages)
from train import batches,checked,guidance,stream,pair_info
from choice_fit import dump,peak

COUNT=BATCHES[SIDE]
MICRO=40 if SIDE=="wisig" else 5


def create(arm):
    torch.manual_seed(SEED)
    net=Field(arm).cuda()
    return net,torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001)


def update(api,base,guide,field,opt,cpu,step):
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv=[t.cuda(non_blocking=True) for t in cpu[:3]]
    extra,which=[t.cuda(non_blocking=True) for t in cpu[6:]]
    y=y[inv].reshape(40,3,-1)
    b.record()
    progress=step/(6*COUNT)
    opt.param_groups[0]["lr"]=.00001+.00017*(1.+math.cos(math.pi*progress))
    opt.zero_grad(set_to_none=True)
    values=[]
    for i in range(0,40,MICRO):
        sl=slice(i,i+MICRO)
        inp=torch.cat((x[sl,None],y[sl]),1).flatten(0,1)
        data=stages(api,base,inp)
        loss,items=objective(field,data,x[sl],extra[sl],which[sl],guide,progress)
        (loss*(MICRO/40)).backward()
        values.append(items)
    torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    c.record()
    return torch.stack(values).mean(0),(a,b,c),int((cpu[6]==0).sum())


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
        check(torch.allclose(base(sample[:4]),parts[-1],atol=5.e-5,rtol=5.e-5) and
              torch.count_nonzero(net(parts))==0,"initial correction")
    loss,_,count=update(api,base,guide,net,opt,cpu,1000)
    check(torch.isfinite(loss).all(),"training failure")
    with torch.no_grad():
        fields={a:net if a=="PEER" else Field(a).cuda().eval() for a in FITS}
        port=Portfolio(api,base,fields)
        models=list(api.paper.readers(SIDE))
        check(tuple(m[0] for m in models)==SEEDS,"reader seeds")
        pred,_=shared_batch(api,models,port,outputs(),sample)
        check(pred.shape==(len(sample),7,3) and torch.isfinite(port.single("CAG",sample[:1])).all(),
              "prediction shape")
    save(ROOT/"smoke.json",dict(side=SIDE,run=RUN,query_reads=0,peak_mib=peak(),noise_pairs=count,loss=loss.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def fit(arm):
    check(arm in FITS,"invalid fit")
    folder=ROOT/arm
    folder.mkdir()
    batches(SIDE,"ALL",0)
    api=reader_api(SIDE)
    base=foundation(SIDE,"cuda")
    guide,_=guidance(api,SIDE)
    field,opt=create(arm)
    size=sum(p.numel() for p in field.parameters())
    total=COUNT*6
    cfg=dict(side=SIDE,arm=arm,fit=arm,run=RUN,cycle=CYCLE,trainable=size,seed=SEED,
             parent=str(PARENTS[SIDE]/"final.pt"),bank=str(source(SIDE,"ALL")),total_steps=total,
             micro=MICRO,reader=SEEDS[0 if SIDE=="wisig" else 1],precision="FP32",start_step=0,
             u_tx_reads=0,query_reads=0)
    save(folder/"config.json",cfg)
    step=pairs=0
    stats=np.zeros(4)
    start=time.perf_counter()
    timers=[]
    for visit in range(6):
        for j,cpu,decode,wait in stream(SIDE,"ALL",visit,0):
            step+=1
            values,events,n=update(api,base,guide,field,opt,cpu,step)
            timers.append(events)
            pairs+=n
            stats[:2]+=[decode,wait]
            if step in (1,10,40) or step%100==0 or j+1==COUNT:
                torch.cuda.synchronize()
                stats[2:]+=np.sum([[a.elapsed_time(b),b.elapsed_time(c)] for a,b,c in timers],0)*.001
                timers.clear()
                elapsed=time.perf_counter()-start
                tmp=folder/"progress.tmp"
                save(tmp,dict(step=step,total=total,visit=visit,batch=j+1,noise_pairs=pairs,
                              peak_mib=peak(),seconds=elapsed,decode_wait_h2d_train_s=stats.tolist(),
                              loss=values.tolist()))
                tmp.replace(folder/"progress.json")
                print("FIT",step,total,round(elapsed,2),peak(),pairs,values.tolist(),flush=True)
            if step%500==0 or j+1==COUNT:
                tmp=folder/"resume.tmp"
                dump(tmp,dict(step=step,field=field.state_dict(),optimizer=opt.state_dict(),noise_pairs=pairs))
                tmp.replace(folder/"resume.pt")
    check(step==total,"missing batches")
    dump(folder/"teacher.pt",dict(side=SIDE,run=RUN,key=arm,parent=cfg["parent"],cycle=CYCLE,step=step,
                                 field=field.state_dict()))
    save(folder/"frozen.json",dict(step=step,source=cfg,cycle=CYCLE,noise_pairs=pairs,query_reads=0,
         params=size+559019,seconds=time.perf_counter()-start,peak_mib=peak(),decode_wait_h2d_train_s=stats.tolist()))


def validate_all():
    from choice_validate import validate
    for arm in ARMS[len(FITS):]:
        src=ROOT/SOURCE[arm]
        dest=ROOT/arm
        dest.mkdir()
        freeze=read(src/"frozen.json")
        cfg=dict(freeze["source"],arm=arm,shared_field=SOURCE[arm])
        save(dest/"config.json",cfg)
        os.link(src/"teacher.pt",dest/"teacher.pt")
        save(dest/"frozen.json",dict(freeze,source=cfg))
    api=reader_api(SIDE)
    port=load(api)
    _,port.exact=guidance(api,SIDE)
    validate(port,outputs())
