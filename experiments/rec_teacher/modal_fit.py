"""Train on paired source residuals. The PAMF derivative only reweights real signal errors."""
import math
import time
import numpy as np
import torch
from torch.nn import functional as F

from common import BATCHES,CYCLE,CARRIER,K,RUN,SEED,SIDE,SEEDS,check,read,reader_api,save,source
from choice_fit import BLOCK,COUNT,MICRO,dump,peak
from inherited import foundation,PARENTS
from modal import ARMS,DIM,ROOT,Frame,Portfolio,Teacher,load_teacher,outputs
from train import batches,checked,guidance,tensor


def build(api):
    guide,_=guidance(api,SIDE)
    return Frame(api,foundation(SIDE,"cuda")),guide


def extract(port,y,clean):
    frame,guide=port
    x,ctx=frame.encode(y)
    with torch.no_grad():
        anchor=guide(clean)[1]
    z=ctx[0].detach().requires_grad_(True)
    loss=(1-F.cosine_similarity(guide(z)[1],anchor)).sum()
    g,=torch.autograd.grad(loss,z)
    if CARRIER:
        from carrier import physical_target
        return x,physical_target(frame,ctx,clean),frame.response(ctx,g)
    return x,frame.target(ctx,clean),frame.response(ctx,g)


def encode(port,cpu):
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv,tx,rx,phy=[v.cuda(non_blocking=True) for v in cpu[:6]]
    z=torch.cat((x[:,None,:],y[inv].reshape(40,3,-1)),1).flatten(0,1)
    ref=x.repeat_interleave(4,0)
    b.record()
    data=[extract(port,v,w) for v,w in zip(z.split(MICRO),ref.split(MICRO))]
    ph=torch.stack((phy[...,4]/30,phy[...,5].clamp_min(.01).log()/3,phy[...,6]/2),-1).clamp(-3,3)
    values=[torch.cat(t) for t in zip(*data)]+[tx,rx,ph]
    c.record()
    row=[t.detach().cpu() for t in values]+[cpu[6]]
    return row,(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001)


def new_model(arm):
    torch.manual_seed(SEED)
    model=Teacher(arm).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.02)
    return model,opt


def optimize(net,opt,data):
    opt.zero_grad(set_to_none=True)
    loss,details=net.objective(*data)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return details


def smoke():
    from choice_eval import shared_batch
    y,t=next(batches(SIDE,"ALL",0))
    cpu=checked(SIDE,y,t)+[tensor(t["scene"][:,0,0].astype(np.int64))]
    api=reader_api(SIDE)
    port=build(api)
    rows,_=encode(port,cpu)
    check(rows[0].shape==(160,DIM) and all(torch.isfinite(t).all() for t in rows),"source encoding")
    net,opt=new_model(ARMS[-1])
    sample=cpu[0][:MICRO].cuda()
    x,ctx=port[0].encode(sample)
    with torch.no_grad():
        before=port[0].render(ctx,net(x))
        check(torch.equal(before,ctx[0]) and torch.allclose(before,port[0].parent(sample),atol=5e-5,rtol=5e-5),
              "nonzero initial edit")
    losses=optimize(net,opt,[u.cuda() for u in rows[:6]])
    check(torch.isfinite(losses).all(),"training loss")
    with torch.no_grad():
        heads={a:(net if a==ARMS[-1] else Teacher(a).cuda().eval()) for a in ARMS}
        full=Portfolio(api,heads)
        models=list(api.paper.readers(SIDE))
        check(tuple(m[0] for m in models)==SEEDS,"readouts")
        pred,_=shared_batch(api,models,full,outputs(),sample)
        single=full.single(ARMS[-1],sample[:1])
        check(pred.shape==(len(sample),7,3) and torch.isfinite(single).all(),"inference")
    save(ROOT/"smoke.json",dict(side=SIDE,run=RUN,query_reads=0,peak_mib=peak(),
                                gradient_weight=float(rows[2][:,:128].mean()),losses=losses.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def block(visit,offset):
    data=torch.load(ROOT/f"v{visit}"/f"{offset}.pt",map_location="cpu",weights_only=True)
    check(data[0].shape==(BLOCK,160,DIM),"wrong source block")
    return [z.cuda() for z in data]


def fit(arm):
    folder=ROOT/arm
    folder.mkdir()
    net,opt=new_model(arm)
    start=time.perf_counter()
    step=0
    stats=np.zeros(4)
    seconds=0
    sizes=[]
    total=6*COUNT
    for visit in range(6):
        cfg=read(ROOT/f"v{visit}"/"complete.json")
        check((cfg["side"],cfg["run"],cfg["cycle"],cfg["visit"],cfg["step"])==
              (SIDE,RUN,CYCLE,visit,COUNT),"source mismatch")
        stats+=cfg["decode_wait_h2d_train_s"]
        seconds+=cfg["seconds"]
        sizes.append(cfg["peak_mib"])
        for off in range(0,COUNT,BLOCK):
            data=block(visit,off)
            for row in zip(*data[:6]):
                step+=1
                opt.param_groups[0]["lr"]=.00012*min(1.,step/200)*(.525+.475*math.cos(math.pi*step/total))
                values=optimize(net,opt,row)
            if step==BLOCK or step%250==0 or off+BLOCK==COUNT:
                torch.cuda.synchronize()
                tmp=folder/"progress.tmp"
                save(tmp,dict(step=step,visit=visit,batch=off+BLOCK,peak_mib=peak(),seconds=time.perf_counter()-start))
                tmp.replace(folder/"progress.json")
                print("FIT",step,total,round(time.perf_counter()-start,2),peak(),values.tolist(),flush=True)
            if step%1000==0 or off+BLOCK==COUNT:
                tmp=folder/"resume.tmp"
                dump(tmp,dict(step=step,teacher=net.state_dict(),optimizer=opt.state_dict()))
                tmp.replace(folder/"resume.pt")
    check(step==total,"missing source visits")
    fit_s=time.perf_counter()-start
    size=sum(p.numel() for p in net.parameters())
    cfg=dict(run=RUN,side=SIDE,arm=arm,seed=SEED,cycle=CYCLE,bank=str(source(SIDE,"ALL")),
             start_step=0,trainable=size,total_steps=total,reader=SEEDS[0 if SIDE=="wisig" else 1],
             parent=str(PARENTS[SIDE]/"final.pt"),query_reads=0,u_tx_reads=0,precision="FP32")
    save(folder/"config.json",cfg)
    dump(folder/"teacher.pt",dict(run=RUN,side=SIDE,arm=arm,parent=cfg["parent"],teacher=net.state_dict()))
    save(folder/"frozen.json",dict(step=step,visit=5,batch=COUNT,cycle=CYCLE,query_reads=0,params=size+559019,
         source=cfg,fit_s=fit_s,seconds=seconds+fit_s,peak_mib=max(peak(),*sizes),decode_wait_h2d_train_s=stats.tolist()))


@torch.no_grad()
def probes(heads):
    # L_s TX, L_s/U_s RX. Only for leakage diagnosis, no readout used at deployment.
    store={a:[[],[],[]] for a in heads}
    for off in range(0,200,BLOCK):
        x,_,_,tx,rx,_,_=block(0,off)
        forms=x.view(-1,4,DIM)[:,1:].reshape(-1,DIM)
        for a,net in heads.items():
            store[a][0].append(net.context(forms[:,128:]))
            store[a][1].append(tx.flatten().repeat_interleave(3))
            store[a][2].append(rx.flatten().repeat_interleave(3))
    first=block(5,0)
    scene=first[6].flatten()
    same=(scene[:,None]==scene[None,:])&~torch.eye(len(scene),dtype=torch.bool,device=scene.device)
    wrong=same.float().argmax(1)
    check(same.any(1).all(),"missing matched scenes")
    result={}
    for a,net in heads.items():
        code,tx,rx=[torch.cat(t) for t in store[a]]
        def solve(y,k):
            ok=y>=0
            h=code[ok].double()
            z=F.one_hot(y[ok],k).double()
            gram=h.T@h+torch.eye(64,device=h.device)
            return torch.cholesky_solve(h.T@z,torch.linalg.cholesky(gram)).float()
        # Diagnose on a separate training block, never query. Hold the packet residual fixed.
        x=first[0][:,1::4].reshape(-1,DIM)
        target=first[1][:,1::4].flatten(0,1)
        if CARRIER:
            from carrier import target_for
            # Diagnostic errors use each model's actual training coordinates.
            target=target_for(a,target)
        c=net.context(x[:,128:])
        donor=c.view(-1,4,64).roll(2,1).reshape(-1,64)
        other=c.view(-1,4,64)[wrong].reshape(-1,64)
        err=[float(F.smooth_l1_loss(net.residual(net.stem(x),t,x),target,beta=.12))
             for t in (c,donor,other,torch.zeros_like(c))]
        result[a]=(solve(tx,K[SIDE]),solve(rx,5),err)
    return result


def validate_all():
    from choice_validate import validate
    api=reader_api(SIDE)
    heads={a:load_teacher(a) for a in ARMS}
    port=Portfolio(api,heads,True)
    port.probes=probes(heads)
    validate(port,outputs())
