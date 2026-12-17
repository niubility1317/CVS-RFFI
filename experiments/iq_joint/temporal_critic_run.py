"""Matched soft and decisive policies on the same action critic and ground observations."""
import sys
import torch

import bindings as b
from temporal_critic import ARMS,design,origin,Critic,CriticInverse,temporal,teacher_effect
from action_surface_run import SHARDS, DRAW_SEED, prepare, coverage
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from measure_run import predict_native
from packet_metric_run import RUN as PARENT
from repeated_benefit import supervision,loss_fn
from repeated_benefit_run import held,fit_head
from risk_field_run import clip_folds
from supported_repair_run import RUN as ORIGINAL, metadata as pv_metadata

RUN="20261217-phase1-iq-temporal-critic-wisig-lora-m22-r72"


def metadata(side,key):
    time,effect,decision=design(key)
    first=origin(key)
    m=pv_metadata(side,"PV1")
    root=ORIGINAL if first=="PV1" else RUN
    return dict(m,stage=key,temporal=time,effect=effect,decision=decision,origin=first,
                bank=m["bank"] if first=="PV1" else (b.RUNS/RUN/side).as_posix(),
                reused=key!=first,fit_source=(b.RUNS/root/side/first/"final.pt").as_posix(),
                updates=0 if key!=first else m["steps"])


def data(side,meta):
    bundles=[]
    for i in range(SHARDS):
        d=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if (d["index"],d["side"],d["source"],d["seed"],d["parent"])!=(
                i,side,meta["source"],DRAW_SEED,meta["parent"]):
            raise ValueError("Wrong source response file")
        bundles.append(d["data"])
    x,_,w,t,_,_,effect,info=[torch.cat(q) for q in zip(*bundles,strict=True)]
    counts=coverage(side,info)
    if x.shape!=(20000,16,54) or effect.shape!=(20000,1,8):
        raise ValueError("Incomplete temporal or identity response")
    gain,active,_=supervision(w,t,None,0)
    if meta["effect"]:
        gain=gain+.3*(effect-(t[...,:1]-t[...,1:]))
    return x.cuda(),w.cuda(),t.cuda(),gain.cuda(),active.cuda(),info[:,1].cuda(),counts


def smoke(side):
    net=CriticInverse("TC9",b.N[side],native_model(side,"PM0",b.RUNS/PARENT)).cuda()
    from refine_run import training_bank
    from action_surface import chart
    x=b.tensor(training_bank(side,b.source_parent(side))[:10,1])
    a,z,frame,features=chart(net.prior,x)
    extra=temporal(frame,features)
    if extra.shape!=(10,16,54) or not extra.isfinite().all():
        raise ValueError("Malformed temporal features")
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    with torch.no_grad():
        pred,_=b.forward(ref,exact(torch.cat([a,z])),side)
        q=torch.stack(pred.chunk(2),1)
        change=teacher_effect(q,q[:,0])
        if not change.isfinite().all():
            raise ValueError("Invalid teacher intervention")
        y=net.eval()(x)
        torch.testing.assert_close(net(x[:1]),y[:1],atol=5.e-5,rtol=2.e-4)
    rx=torch.arange(5,device=x.device).repeat(2)
    loss=loss_fn(net.value(extra),change.expand(-1,-1,8),torch.ones_like(change),rx)
    loss.backward()
    if not loss.isfinite() or clip_folds(net.value).min()<=0:
        raise ValueError("Invalid cross-view gradients")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit_or_bind(side,key,out,meta,expected=None):
    model=CriticInverse(key,b.N[side])
    if meta["reused"]:
        first=meta["origin"]
        from pathlib import Path
        src=Path(meta["fit_source"]).parent
        if expected is None:
            expected=pv_metadata(side,first) if first=="PV1" else metadata(side,first)
        previous=b.read(src/"frozen.json")
        if any(k not in previous or previous[k]!=v for k,v in expected.items()):
            raise ValueError("Attempted cross-run or cross-side reuse")
        load(src/"final.pt",model)
        counts=b.read(src/"coverage.json")
        admitted=previous["admitted"]
        elapsed=0.
        peak=0
    else:
        x,w,t,gain,active,rx,counts=data(side,meta)
        torch.manual_seed(meta["seed"])
        net=Critic(key).cuda()
        elapsed=fit_head(net,x,gain,active,rx,6,side,meta["stage"])
        admitted=held(net.eval(),x,rx,active,t,w)
        model.prior=native_model(side,"PM0",b.RUNS/PARENT)
        model.value.load_state_dict(net.cpu().state_dict())
        peak=torch.cuda.max_memory_allocated()//2**20
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,admitted=admitted,params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in model.value.parameters()),peak_MiB=peak,seconds=elapsed))
    print("FROZEN",side,key,meta["origin"],flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]),run_id=RUN,augment=temporal,effect=teacher_effect)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        fit_or_bind(side,key,out,meta)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong critic or decision")
        net=load(out/"final.pt",CriticInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unknown phase or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
