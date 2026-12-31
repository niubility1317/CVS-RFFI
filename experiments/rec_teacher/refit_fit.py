"""Continue each matching cycle-8 field. Original optimizer state is never reused."""
import math
import os
import torch
from common import (METRIC,BATCHES,CYCLE,FIELD_RUN,RUN,SIDE,SEEDS,check,read,reader_api,save)
from inherited import foundation
from periodic import SEED,stages
from refit import ARMS,FITS,ROOT,Portfolio,Renew,lineage,load,outputs
from refit_loss import objective
from stacked import UPDATE,load_field
from receiver import omitted
from receiver_fit import keep_batch,MICRO
from train import batches,checked,guidance,pair_info
from choice_fit import dump,peak


def initialize(key,guide):
    if METRIC:
        from metric_loss import build_support
        guide.support=build_support(key,guide)
    torch.manual_seed(SEED)
    net=Renew(load_field(key).train().requires_grad_(True)).cuda()
    opt=torch.optim.AdamW([{"params":net.field.parameters()},{"params":net.risk.parameters()}],
                          lr=.00005,weight_decay=.001)
    return net,opt


def update(api,base,guide,net,opt,cpu,arm,step):
    y,x,extra,which,counts,labeled=keep_batch(cpu,arm)
    skip=omitted(arm)
    tx=cpu[3] if skip is None else cpu[3][cpu[4]!=skip]
    if METRIC:
        from metric_loss import objective as metric_objective
        rx=cpu[4] if skip is None else cpu[4][cpu[4]!=skip]
    pairs=int((extra==0).sum())
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,extra,which=[v.cuda(non_blocking=True) for v in (y,x,extra,which)]
    if not METRIC:
        tx=tx.cuda(non_blocking=True)
    y=y.reshape(len(x),3,-1)
    b.record()
    progress=step/(6*BATCHES[SIDE])
    for group,lr in zip(opt.param_groups,(.00005,.0004)):
        group["lr"]=lr*(.55+.45*math.cos(math.pi*progress))
    opt.zero_grad(set_to_none=True)
    rows=[]
    for i in range(0,len(x),MICRO):
        sl=slice(i,i+MICRO)
        inp=torch.cat((x[sl,None],y[sl]),1).flatten(0,1)
        parts=stages(api,base,inp)
        if METRIC:
            loss,values=metric_objective(net,parts,x[sl],tx[sl],extra[sl],which[sl],guide,rx[sl],step)
        else:
            loss,values=objective(net,parts,x[sl],tx[sl],extra[sl],which[sl],guide)
        weight=len(x[sl])/len(x)
        (loss*weight).backward()
        rows.append(weight*values)
    for subnet in (net.field,net.risk):
        torch.nn.utils.clip_grad_norm_(subnet.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    c.record()
    return torch.stack(rows).sum(0),(a,b,c),pairs,counts,labeled


def freeze(arm,net,cfg,counts,labeled,pairs,seconds,stats):
    d=dict(side=SIDE,run=RUN,arm=arm,parent=cfg["parent"],cycle=CYCLE,step=cfg["total_steps"],
           field_run=FIELD_RUN,net=net.state_dict(),counts=counts.tolist())
    f=dict(step=d["step"],source=cfg,cycle=CYCLE,noise_pairs=pairs,query_reads=0,
           params=cfg["trainable"]+559019,seconds=seconds,peak_mib=peak(),
           counts=counts.tolist(),observations=int(counts.sum())*3,labeled_counts=labeled.tolist(),
           decode_wait_h2d_train_s=stats.tolist())
    lineage(arm,d,f)
    dump(ROOT/arm/"teacher.pt",d)
    save(ROOT/arm/"frozen.json",f)


def smoke():
    from choice_eval import shared_batch
    from choice_fit import MICRO as PREDICT
    y,t=next(batches(SIDE,"ALL",0))
    cpu=checked(SIDE,y,t)+pair_info(t)
    api=reader_api(SIDE)
    base=foundation(SIDE,"cuda")
    guide,_=guidance(api,SIDE)
    net,opt=initialize("FULL",guide)
    example=torch.cat((cpu[0],cpu[0]))[:PREDICT].cuda()
    old={k:load_field(k) for k in FITS}
    with torch.no_grad():
        parts=stages(api,base,example[:4])
        check(torch.equal(net.field(parts),old["FULL"](parts)),"not the same starting field")
    report,_,n,_,_=update(api,base,guide,net,opt,cpu,"FULL",1)
    check(torch.isfinite(report).all(),"invalid loss")
    with torch.no_grad():
        port=Portfolio(api,base,old,{"FULL":net.eval()})
        readers=list(api.paper.readers(SIDE))
        check(tuple(m[0] for m in readers)==SEEDS,"readout order")
        pred,_=shared_batch(api,readers,port,outputs(),example)
        check(pred.shape==(len(example),7,3),"incorrect readout shape")
        chk=port(example[:1])[0]
        for k,op in outputs().items():
            check(torch.allclose(port.single(k,example[:1]),chk[:,op(example[:1],None)[0]],
                                 atol=.0001,rtol=.0001),"single packet differs")
    save(ROOT/"smoke.json",dict(run=RUN,side=SIDE,query_reads=0,peak_mib=peak(),pairs=n,loss=report.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def validate_all():
    from choice_validate import validate
    api=reader_api(SIDE)
    port=load(api,source=True)
    _,port.exact=guidance(api,SIDE)
    f=read(ROOT/"FULL"/"frozen.json")
    field_size=sum(p.numel() for p in port.old["FULL"].parameters())
    for a in ARMS:
        dest=ROOT/a
        dest.mkdir()
        prior=a=="PRIOR"
        cfg=dict(f["source"],arm=a,fit=["cycle8-FULL" if prior else "FULL"],readout=a)
        if prior:
            cfg.update(trainable=0,total_steps=0,bank=None,reader=None)
            if METRIC:
                cfg.pop("support")
                cfg.pop("guide_view")
                cfg["method"]="cycle8-PEER"
        saved=dict(f,source=cfg)
        if a not in ("RISK","CLEAN","GUARD"):
            saved["params"]=559019+field_size
        if prior:
            saved.update(step=0,seconds=0.,peak_mib=0,observations=0,noise_pairs=0,
                         decode_wait_h2d_train_s=[0.]*4)
            for key in ("counts","labeled_counts"):
                del saved[key]
        save(dest/"config.json",cfg)
        save(dest/"frozen.json",saved)
        os.link((UPDATE if prior else ROOT)/"FULL"/"teacher.pt",dest/"teacher.pt")
    validate(port,outputs(),excluded=True)
    validate(port,outputs())
