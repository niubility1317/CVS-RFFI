"""Matched noise contrasts on the complete, fixed source set of r85."""
import sys
import time
import torch
import bindings as b
import fingerprint_preserve_run as fp
import motion_field_run as mt
from motion_twins import ARMS,Motion,Recovery,features,design,group,first,objective,paired_order
from fit import policy
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-motion-twins-wisig-lora-m16-r86"
SEED=2026122501


def metadata(side,key):
    rich,paired=design(key)
    lead=first(key)
    original=mt.metadata(side,"MTF4")
    return dict(original,stage=key,origin=lead,rich=rich,paired=paired,elastic=key!=lead,
                updates=mt.UPDATES if key==lead else 0,shared_prediction=lead)


def read_shard(side,i):
    path=b.RUNS/mt.RUN/side/f"shard{i}.pt"
    q=torch.load(str(path),weights_only=True,map_location="cpu",mmap=True)
    if q["meta"]!=mt.metadata(side,mt.ARMS[0]) or q["index"]!=i:
        raise ValueError("Mismatched motion records")
    return q["data"]


def original(side,i,info):
    q=torch.load(str(b.RUNS/fp.RUN/side/f"shard{i}.pt"),weights_only=True,map_location="cpu",mmap=True)
    if any(q.get(k)!=v for k,v in fp.header(side,i).items()) or not torch.equal(q["data"][-1],info):
        raise ValueError("Mismatched receiver, packet, scene or draw")
    return q["data"][:2]


@torch.no_grad()
def bank(side,rich):
    parts=[]
    for i in range(4):
        x,gains,local,ids=read_shard(side,i)
        descriptor=x[:,0].cuda()
        if rich:
            y,z=original(side,i,ids)
            batch=56 if side=="lora" else 256
            extended=torch.cat([features(a.cuda(),c.cuda(),True) for a,c in
                                zip(y.split(batch),z.split(batch),strict=True)])
            torch.testing.assert_close(extended[:,:,:26],descriptor,atol=1.e-5,rtol=1.e-4)
            descriptor=extended
        parts.append((descriptor,gains.cuda(),local.cuda(),ids))
    data=[torch.cat(t) for t in zip(*parts,strict=True)]
    return (*data,mt.coverage(side,data[-1]))


def smoke(side):
    x,_,_,info=read_shard(side,0)
    raw,stored=original(side,0,info)
    net=Recovery(ARMS[-1],b.N[side])
    net.base=mt.native_model(side,"TC1",b.RUNS/fp.TC)
    net=net.cuda().eval().requires_grad_(False)
    ref,exact,_=b.get_reader(side)
    guard=mt.FrozenStudy("FG04")
    guard.begin_reader(ref)
    y=raw[:8].cuda()
    with torch.no_grad():
        anchor=net.base(y)
        torch.testing.assert_close(anchor,stored[:8].cuda(),atol=5.e-5,rtol=3.e-4)
        torch.testing.assert_close(net.inputs(y,stored[:8].cuda())[:,:,:26],x[:8,0].cuda())
        for key in group(ARMS[-1]):
            net.key=key
            full=net(y)
            torch.testing.assert_close(full[:1],net(y[:1]),rtol=3.e-4,atol=5.e-5)
            if not b.forward(ref,exact(full),side)[0].isfinite().all():
                raise ValueError("Invalid reader")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,key):
    rich,paired=design(key)
    start=time.monotonic()
    x,gains,local,ids,counts=bank(side,rich)
    rx=ids[:,1].cuda()
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=Motion(90 if rich else 26).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,mt.UPDATES,eta_min=.00005)
    history=[]
    step=0
    for _ in range(6):
        total=0.
        for ix in paired_order(ids,gen).cuda():
            opt.zero_grad(set_to_none=True)
            loss=objective(net,x[ix],gains[ix],local[ix],rx[ix],paired)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite paired objective")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=loss.detach()
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,key,step,float(loss),round(time.monotonic()-start,2),flush=True)
        history.append(float(total/200))
    if step!=mt.UPDATES:
        raise ValueError("Incomplete training")
    mt.freeze(side,group(key),b.RUNS/RUN/side,metadata,key,net,counts,history,
              time.monotonic()-start,torch.cuda.max_memory_allocated()//2**20,step,Recovery)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only a group lead can train or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        mt.predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery)
    else:
        raise ValueError("Wrong stage or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
