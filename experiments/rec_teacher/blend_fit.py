"""One assigned cycle per side. Train only same-packet mixers, not the PGT2 or field."""
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from common import (BATCHES, CYCLE, FIELD_RUN, RUN, SEED, SEEDS, SIDE,
                    check, reader_api, save, source)
from blend import ACTIONS, ARMS, ROOT, Mixer, Portfolio, inputs, load, outputs
from carrier import reference_rotation
from choice_fit import dump, peak
from inherited import PARENTS, rms
from stacked import fold_edits
from train import batches, checked, guidance, stream

COUNT=BATCHES[SIDE]
MICRO=40 if SIDE=="wisig" else 10
GUIDED=("FID","OPEN","STABLE")


def grouped(cpu):
    y,x,inv,tx,rx=cpu[:5]
    pos=torch.where(tx>=0)[0]
    neg=torch.where(tx<0)[0]
    check(len(pos)==4 and len(neg)==36 and (tx[neg]==-1).all(),"unexpected label mask")
    order=torch.cat((pos,neg))
    views=torch.cat((x[order,None],y[inv.reshape(40,3)[order]]),1)
    return views,rx[order],tx[pos],rx[pos]


def pair_geometry(teacher,restored,tx,rx):
    check(len(tx)==4 and (tx>=0).all(),"invalid proxy rectangle")
    same=tx[:,None]==tx[None]
    cross=rx[:,None]!=rx[None]
    pos=same & cross
    alt=~same & cross
    check((pos.sum(1)==1).all() and (alt.sum(1)==1).all() and (same.sum(1)==2).all(),
          "broken cross-receiver rectangle")
    plus=teacher[pos.long().argmax(1)]
    minus=teacher[alt.long().argmax(1)]
    diff=restored-teacher[:,None]
    match=(-(diff*plus[:,None]).sum(-1)).relu()
    intrude=((diff*minus[:,None]).sum(-1)).relu()
    return (match+intrude).mean()


def loss_fn(arm,z,v,x,guide,labels,progress):
    b=len(x)
    ref=(x/rms(x)).repeat_interleave(4,0)
    with torch.no_grad():
        rotate=reference_rotation(z,ref)
        rotation=rotate*torch.polar(torch.ones_like(z.real[:,:1]),
                    (ref*(z*rotate).conj()).mean(1,True).angle())
        err=(z/rms(z)*rotation-ref).abs().square().mean(-1)
    aligned=v/rms(v)*rotation
    ratio=((aligned-ref).abs().square().mean(-1)/(err+.003)).reshape(b,4)
    wave=ratio[:,1:].mean()
    keep=ratio[:,0].mean()
    power=(rms(v-z)/rms(z)).square().mean()
    physical=.18*wave+.12*keep+.5*power
    feat=soft=pair=stability=v.real.new_zeros(())
    if arm in GUIDED:
        with torch.no_grad():
            target,h0=guide(x)
            h0=F.normalize(h0.flatten(1),dim=1)
            confidence=target.softmax(1).amax(1).square()
        logits,h=guide(v)
        h=F.normalize(h.flatten(1),dim=1).reshape(b,4,-1)
        feat=(1-(h*h0[:,None]).sum(-1)).mean()
        soft=(F.kl_div((logits/2).log_softmax(1),(target/2).softmax(1).repeat_interleave(4,0),
                       reduction="none").sum(-1).view(b,4)*4*confidence[:,None]).mean()
        if labels is not None and arm in ("OPEN","STABLE"):
            pair=pair_geometry(h0[:4],h[:4],*labels)*(40/b)
        if arm=="STABLE":
            stability=(h[:,1:]-h[:,1:].mean(1,keepdim=True)).square().sum(-1).mean()
    full=physical+min(1.,progress/.12)*(.60*feat+.035*soft+.25*pair+.30*stability)
    return full,torch.stack((full,wave,keep,power,feat,soft,pair,stability)).detach()


def new_model(arm):
    torch.manual_seed(SEED)
    net=Mixer(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    return net,opt


def update(port,net,opt,guide,cpu,step):
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    batch,rx,labels,rx_l=grouped(cpu)
    batch=batch.cuda(non_blocking=True)
    labels=(labels.cuda(),rx_l.cuda())
    b.record()
    progress=step/(6*COUNT)
    opt.param_groups[0]["lr"]=.000015+.0001925*(1.+math.cos(math.pi*progress))
    opt.zero_grad(set_to_none=True)
    stats=[]
    for i in range(0,40,MICRO):
        sl=slice(i,i+MICRO)
        x=batch[sl,0]
        with torch.no_grad():
            parts,_=port.parts(batch[sl].flatten(0,1))
            peer=fold_edits(port.folds,parts,rx[sl].repeat_interleave(4),40)
            data=inputs(parts,peer)
        v=net(data)
        loss,report=loss_fn(net.arm,parts[-1],v,x,guide,labels if i==0 else None,progress)
        (loss*(MICRO/40)).backward()
        stats.append(report)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    c.record()
    return torch.stack(stats).mean(0),(a,b,c)


def smoke():
    from choice_eval import shared_batch
    from choice_fit import MICRO as PREDICT
    # Resolve this release’s precomputed bank before archived reader imports.
    cpu=checked(SIDE,*next(batches(SIDE,"ALL",0)))
    api=reader_api(SIDE)
    nets={a:new_model(a)[0] for a in ARMS}
    port=Portfolio(api,nets,source=True)
    guide,_=guidance(api,SIDE)
    y=torch.cat((cpu[0],cpu[0]))[:PREDICT].cuda()
    with torch.no_grad():
        z=port(y)[0]
        check(torch.equal(z[:,5:],z[:,0:1].expand(-1,6,-1)) and
              torch.allclose(z[:,0],port.base(y),atol=5.e-5,rtol=5.e-5),"parent drift")
    net,opt=new_model("STABLE")
    result,_=update(port,net,opt,guide,cpu,COUNT)
    check(torch.isfinite(result).all(),"nonfinite loss")
    nets["STABLE"]=net.eval()
    with torch.no_grad():
        readers=list(api.paper.readers(SIDE))
        check(tuple(r[0] for r in readers)==SEEDS,"invalid readouts")
        pred,_=shared_batch(api,readers,port,outputs(),y)
        check(pred.shape==(len(y),7,3) and torch.isfinite(port.single("STABLE",y[:1])).all(),"batch")
    save(ROOT/"smoke.json",dict(run=RUN,side=SIDE,query_reads=0,peak_mib=peak(),loss=result.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def fit(arm):
    check(arm in ARMS,"unknown fit")
    dst=ROOT/arm
    dst.mkdir()
    batches(SIDE,"ALL",0)
    api=reader_api(SIDE)
    port=Portfolio(api,{},source=True)
    guide=guidance(api,SIDE)[0] if arm in GUIDED else None
    net,opt=new_model(arm)
    num=sum(p.numel() for p in net.parameters())
    params=num+sum(p.numel() for m in (port.base,port.update) for p in m.parameters())
    cfg=dict(run=RUN,side=SIDE,arm=arm,seed=SEED,cycle=CYCLE,bank=str(source(SIDE,"ALL")),
             trainable=num,field_run=FIELD_RUN,parent=str(PARENTS[SIDE]/"final.pt"),micro=MICRO,
             total_steps=6*COUNT,start_step=0,precision="FP32",u_tx_reads=0,query_reads=0,
             reader=SEEDS[0 if SIDE=="wisig" else 1] if arm in GUIDED else None,
             uses_reader=False)
    save(dst/"config.json",cfg)
    start=time.perf_counter()
    stats=np.zeros(4)
    timers=[]
    step=0
    for visit in range(6):
        for j,cpu,decode,wait in stream(SIDE,"ALL",visit,0):
            step+=1
            report,events=update(port,net,opt,guide,cpu,step)
            timers.append(events)
            stats[:2]+=[decode,wait]
            if step in (1,10,40) or step%100==0 or j+1==COUNT:
                torch.cuda.synchronize()
                stats[2:]+=np.sum([[a.elapsed_time(b),b.elapsed_time(c)] for a,b,c in timers],0)*.001
                timers.clear()
                elapsed=time.perf_counter()-start
                tmp=dst/"progress.tmp"
                save(tmp,dict(step=step,total=6*COUNT,visit=visit,batch=j+1,peak_mib=peak(),
                              seconds=elapsed,decode_wait_h2d_train_s=stats.tolist(),loss=report.tolist()))
                tmp.replace(dst/"progress.json")
                print("FIT",step,6*COUNT,round(elapsed,2),peak(),report.tolist(),flush=True)
            if step%500==0 or j+1==COUNT:
                tmp=dst/"resume.tmp"
                dump(tmp,dict(step=step,source=cfg,mixer=net.state_dict(),optimizer=opt.state_dict()))
                tmp.replace(dst/"resume.pt")
    check(step==6*COUNT,"incomplete fit")
    dump(dst/"teacher.pt",dict(run=RUN,side=SIDE,arm=arm,actions=ACTIONS,cycle=CYCLE,
         field_run=FIELD_RUN,parent=cfg["parent"],step=step,mixer=net.state_dict()))
    save(dst/"frozen.json",dict(step=step,cycle=CYCLE,query_reads=0,params=params,source=cfg,
         peak_mib=peak(),seconds=time.perf_counter()-start,decode_wait_h2d_train_s=stats.tolist()))


def validate_all():
    from choice_validate import validate
    api=reader_api(SIDE)
    port=load(api,source=True)
    _,port.exact=guidance(api,SIDE)
    validate(port,outputs(),excluded=True)
    validate(port,outputs())
