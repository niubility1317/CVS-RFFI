"""Fixed per-visit source encodings. No observation is re-simulated by a GPU worker."""
import math
import time
import numpy as np
import torch

from common import (FAST_LORA,RELIABLE,CROSSFIT,RANKING,STACK,MODAL,BASE,BATCHES,CYCLE,N,RUN,SEED,SIDE,check,read,reader_api,save,source)
from choice import (A,ACTIONS,ARMS,D,Gate,PARENTS,Portfolio,READER,ROOT,UPDATE,load_gate,targets)
if STACK:
    from stacked import (A,ACTIONS,ARMS,D,Gate,Portfolio,ROOT,UPDATE,load_gate,encode as stack_encode)
if RANKING:
    from feature_ranking import encode as stack_encode
if CROSSFIT:
    from crossfit import A,ACTIONS,ARMS,D,Gate,Portfolio,ROOT,UPDATE,load_gate,encode as stack_encode
from train import batches,checked,stream

MICRO=160 if SIDE=="wisig" else 40
COUNT=BATCHES[SIDE]
BLOCK=25
STRIDE=5


def dump(path,obj):
    with path.open("xb") as f:
        torch.save(obj,f)


def peak():
    return torch.cuda.max_memory_reserved()//2**20


def init():
    result={}
    for arm in ARMS:
        torch.manual_seed(SEED)
        result[arm]=Gate(arm).cuda()
    return result


@torch.no_grad()
def encode(portfolio,cpu):
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv,tx,rx=[v.cuda(non_blocking=True) for v in cpu[:5]]
    z=torch.cat((x[:,None,:],y[inv].reshape(40,3,-1)),1).flatten(0,1)
    b.record()
    values=[portfolio(chunk)[1:] for chunk in z.split(MICRO)]
    feat,p=[torch.cat(t) for t in zip(*values)]
    row=(feat,*targets(p,tx,rx))
    c.record()
    data=[t.cpu() for t in row]
    return data,(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001)


def optimize(gates,opt,data):
    opt.zero_grad(set_to_none=True)
    if RELIABLE:
        from reliable import grouped_examples,joint_loss
        folds=grouped_examples(*data)
        losses=torch.stack([joint_loss(g,folds) for g in gates.values()])
    else:
        losses=torch.stack([g.loss(*data) for g in gates.values()])
    losses.sum().backward()
    norms=[]
    for g in gates.values():
        for net in g.nets:
            norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=not RELIABLE))
    if RELIABLE:
        check(torch.isfinite(torch.stack(norms)).all(),"invalid gradient norm")
    opt.step()
    return losses.detach()


def optimizer(gates):
    return torch.optim.AdamW([p for g in gates.values() for p in g.parameters()],lr=.001,weight_decay=.01)


def smoke():
    from choice_eval import shared_batch
    from common import SEEDS
    from choice import select
    cpu=checked(SIDE,*next(batches(SIDE,"ALL",0)))
    api=reader_api(SIDE)
    port=Portfolio(api,source=True) if STACK else Portfolio(api)
    gates=init()
    features,_=(stack_encode if STACK else encode)(port,cpu)
    expected=(160,2,A,D) if STACK and not RANKING else (160,A,D)
    check(features[0].shape==expected and all(torch.isfinite(t).all() for t in features),"source features")
    data=[t.cuda().repeat((STRIDE,)+(1,)*(t.ndim-1)) for t in features]
    loss=optimize(gates,optimizer(gates),data)
    check(torch.isfinite(loss).all(),"gate loss")
    models=list(api.paper.readers(SIDE))
    check(tuple(m[0] for m in models)==SEEDS,"readouts")
    with torch.no_grad():
        y=cpu[0][:MICRO].cuda()
        waves,x,p=port(y)
        check(torch.allclose(waves[:,0],port.base(y),atol=5e-5,rtol=5e-5),"PGT2 drift")
        for g in gates.values():
            act=g(x,p)
            check(torch.equal(act[:1],g(x[:1],p[:1])) and torch.isfinite(select(waves,act)).all(),
                  "batch-dependent gate")
        probe=torch.cat((y,y))[:MICRO]
        result,_=shared_batch(api,models,port,gates,probe)
        check(result.shape==(len(probe),7,3),"predictor shape")
        single=port(y[:1])
        check(single[0].shape==(1,A,N[SIDE]) and torch.isfinite(single[1]).all(),"B1 smoke")
    if FAST_LORA:
        from lora_fast import benchmark
        check(torch.equal(port.exact(waves.flatten(0,1))[0],
              api.b.forward(models[1][1],models[1][2](waves.flatten(0,1)),SIDE)[0]),
              "different source guide")
        save(ROOT/"frontend_benchmark.json",benchmark(api,models,probe))
    save(ROOT/"smoke.json",dict(side=SIDE,run=RUN,query_reads=0,peak_mib=peak(),losses=loss.tolist()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def cache(visit):
    folder=ROOT/f"v{visit}"
    folder.mkdir()
    batches(SIDE,"ALL",visit)
    if STACK:
        port=Portfolio(reader_api(SIDE),source=True)
        extract=stack_encode
    elif MODAL:
        from modal_fit import build,encode as extract
        port=build(reader_api(SIDE))
    else:
        port=Portfolio(reader_api(SIDE))
        extract=encode
    start=time.perf_counter()
    stats=np.zeros(4)
    rows=[]
    for j,cpu,decode,wait in stream(SIDE,"ALL",visit,0):
        values,(copy_s,compute_s)=extract(port,cpu)
        rows.append(values)
        stats+=[decode,wait,copy_s,compute_s]
        if (j+1)%BLOCK==0:
            block=[torch.stack(t) for t in zip(*rows)]
            check(all(torch.isfinite(t).all() for t in block),"nonfinite cache")
            dump(folder/f"{j+1-BLOCK}.pt",block)
            rows.clear()
        if j in (0,9) or (j+1)%100==0 or j+1==COUNT:
            print("CACHE",visit,j+1,COUNT,round(time.perf_counter()-start,2),peak(),flush=True)
    check(not rows and j+1==COUNT,"incomplete cache")
    save(folder/"complete.json",dict(side=SIDE,cycle=CYCLE,visit=visit,step=COUNT,run=RUN,
         seconds=time.perf_counter()-start,peak_mib=peak(),decode_wait_h2d_train_s=stats.tolist()))


def fit():
    from choice_validate import validate
    gates=init()
    opt=optimizer(gates)
    total=COUNT*6
    info=[]
    start=time.perf_counter()
    step=0
    for visit in range(6):
        folder=ROOT/f"v{visit}"
        cfg=read(folder/"complete.json")
        check((cfg["side"],cfg["run"],cfg["cycle"],cfg["visit"],cfg["step"])==
              (SIDE,RUN,CYCLE,visit,COUNT),"wrong visit")
        info.append(cfg)
        for off in range(0,COUNT,BLOCK):
            data=torch.load(folder/f"{off}.pt",map_location="cpu",weights_only=True)
            expected=(BLOCK,160,2,A,D) if STACK and not RANKING else (BLOCK,160,A,D)
            check(data[0].shape==expected,"wrong source block")
            for i in range(0,BLOCK,STRIDE):
                group=[z[i:i+STRIDE].flatten(0,1).cuda() for z in data]
                opt.param_groups[0]["lr"]=.001*min(1.,(step+STRIDE)/200)*(.55+.45*math.cos(math.pi*step/total))
                losses=optimize(gates,opt,group)
                step+=STRIDE
            if step%250==0 or off+BLOCK==COUNT or step==BLOCK:
                tmp=ROOT/"progress.tmp"
                save(tmp,dict(step=step,visit=visit,batch=off+BLOCK,peak_mib=peak(),seconds=time.perf_counter()-start))
                tmp.replace(ROOT/"progress.json")
                print("FIT",step,total,round(time.perf_counter()-start,2),peak(),losses.tolist(),flush=True)
                tmp=ROOT/"resume.tmp"
                dump(tmp,dict(step=step,gates={a:g.state_dict() for a,g in gates.items()},opt=opt.state_dict()))
                tmp.replace(ROOT/"resume.pt")
    torch.cuda.synchronize()
    fit_s=time.perf_counter()-start
    stats=np.sum([r["decode_wait_h2d_train_s"] for r in info],axis=0)
    check(step==total,"missing exposure")
    # One shared source pass and one vector of independent losses. No repeated waveform fits.
    api=reader_api(SIDE)
    portfolio=Portfolio(api,source=True) if STACK else Portfolio(api)
    for arm,gate in gates.items():
        folder=ROOT/arm
        folder.mkdir()
        num=sum(p.numel() for p in gate.parameters())
        deployed=sum(p.numel() for p in gate.nets[0].parameters()) if CROSSFIT else num
        params=deployed+sum(p.numel() for m in (portfolio.base,portfolio.update) for p in m.parameters())
        cfg=dict(run=RUN,side=SIDE,arm=arm,seed=SEED,cycle=CYCLE,bank=str(source(SIDE,"ALL")),
                 start_step=0,trainable=num,total_steps=total,updates=step//STRIDE,reader=READER,
                 uses_reader=not gate.wave,parent=str(PARENTS[SIDE]/"final.pt"),update=str(UPDATE),
                 query_reads=0,u_tx_reads=0,precision="FP32")
        if CROSSFIT:
            cfg.update(exposure=gate.verify_exposure(),deployed_trainable=deployed)
        save(folder/"config.json",cfg)
        dump(folder/"teacher.pt",dict(run=RUN,side=SIDE,arm=arm,update=str(UPDATE),actions=ACTIONS,
                                      gate=gate.state_dict()))
        save(folder/"frozen.json",dict(step=step,visit=5,batch=COUNT,cycle=CYCLE,query_reads=0,
             params=params+(0 if gate.wave else portfolio.guide.params),reader_params=0 if gate.wave else portfolio.guide.params,source=cfg,fit_s=fit_s,shared=True,
             seconds=fit_s+sum(r["seconds"] for r in info),peak_mib=max(peak(),*(r["peak_mib"] for r in info)),
             decode_wait_h2d_train_s=stats.tolist()))
    frozen={a:load_gate(a) for a in ARMS}
    if STACK:
        validate(portfolio,frozen,excluded=True)
    validate(portfolio,frozen)
