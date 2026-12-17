"""Compare all nine actions using the packet-disjoint BQ source features."""
import sys
import time

import torch

import bindings as b
import candidate_benefit_run as parent
from candidate_benefit import choose
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from measure_run import predict_native
from pair_rank import ARMS,design,origin,RankHead,Recovery,objective
from refine_run import training_bank
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-pair-rank-wisig-lora-m32-r76"
STEPS=1200
SEED=2026122102


def metadata(side,key):
    robust,flip,unrestricted,unanimous=design(key)
    base=parent.metadata(side,"BQ0")
    for field in ("joint","guard","hold"):
        del base[field]
    first=origin(key)
    return dict(base,stage=key,origin=first,reused=key!=first,updates=STEPS if first==key else 0,
                robust=robust,flip=flip,unrestricted=unrestricted,unanimous=unanimous)


@torch.no_grad()
def clean_groups(side,info):
    bank=training_bank(side,b.source_parent(side))
    unique,index=info[:,0].unique(sorted=True,return_inverse=True)
    if len(unique)!=800:
        raise ValueError("Unexpected calibration packet count")
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    values=[]
    for ids in unique.split(40):
        x=b.tensor(bank[ids.tolist(),0])
        values.append(b.forward(ref,exact(x),side)[0].softmax(-1))
    guard.end_reader(ref)
    return torch.cat(values)[index.cuda()]


def smoke(side):
    x,local,target,rx,_,info=parent.bank(side,with_ids=True)
    probs=clean_groups(side,info)
    net=Recovery("PR15",b.N[side])
    net.pool=parent.load_pool(side)
    net=net.cuda().eval()
    ids=torch.cat([(rx==i).nonzero().flatten()[:2] for i in range(5)])
    pred=net.head(x[ids],local[ids])
    val=objective(pred,target[ids],rx[ids],probs[ids],True,True)
    val.backward()
    if not val.isfinite() or clip_folds(net.head).min()<=0:
        raise ValueError("Bad rank gradient")
    # Replay stored clean source observations at the exact same packet positions.
    with torch.no_grad():
        a=(info[:,2]==24).nonzero().flatten()[:10 if side=="lora" else 40]
        y=b.tensor(training_bank(side,b.source_parent(side))[info[a,0].tolist(),0])
        pool,ctx,feat=net.pool(y)
        torch.testing.assert_close(ctx,x[a],atol=.00025,rtol=.0005)
        if not feat.isfinite().all():
            raise ValueError("Invalid relative features")
        pick=net.head.choice(ctx,feat)
        z=choose(pool,pick)
        torch.testing.assert_close(z[:1],net(y[:1]),rtol=2.e-4,atol=5.e-5)
        if not z.isfinite().all() or not (pick>=0).all() or not (pick<=8).all():
            raise ValueError("Invalid candidate choice")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit_or_bind(side,key,out,*,definition=metadata,stage=None):
    meta=definition(side,key if stage is None else stage)
    model=Recovery(key,b.N[side])
    if meta["reused"]:
        root=out.parent/meta["origin"]
        expected=definition(side,meta["origin"])
        previous=b.read(root/"frozen.json")
        if any(previous.get(k)!=v for k,v in expected.items()):
            raise ValueError("Wrong benefit model or receiver")
        load(root/"final.pt",model)
        counts=b.read(root/"coverage.json")
        history=previous["history"]
        peak=0
        elapsed=0.
    else:
        x,local,target,rx,counts,info=parent.bank(side,with_ids=True)
        teacher=clean_groups(side,info)
        torch.manual_seed(meta["seed"])
        net=RankHead(key).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
        groups=[(rx==i).nonzero().flatten() for i in range(5)]
        history=[]
        start=time.monotonic()
        step=0
        for epoch in range(6):
            order=torch.stack([q[torch.randperm(len(q),device="cuda")] for q in groups],1)
            total=0.
            for part in order.split(20):
                ix=part.flatten()
                opt.zero_grad(set_to_none=True)
                out_value=net(x[ix],local[ix])
                val=objective(out_value,target[ix],rx[ix],teacher[ix],net.robust,net.flip)
                if not val.isfinite():
                    raise FloatingPointError("Invalid loss")
                val.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                step+=1
                total+=val.detach()
                if step in (1,10) or step%200==0:
                    print("FIT",side,meta["stage"],step,STEPS,float(val),round(time.monotonic()-start,2),flush=True)
            history.append(float(total/len(order.split(20))))
        if step!=STEPS:
            raise ValueError("Incomplete training")
        elapsed=time.monotonic()-start
        peak=torch.cuda.max_memory_allocated()//2**20
        model.pool=parent.load_pool(side)
        model.head.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,history=history,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.head.parameters()),
           peak_MiB=peak,seconds=elapsed))
    print("FROZEN",side,meta["stage"],meta["origin"],flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if stage=="smoke":
        return smoke(side)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        fit_or_bind(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Mismatched model or side")
        net=load(out/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
