"""Replay the same training-source packets, without recomputing the teacher labels."""
import sys
from functools import partial
import torch
import bindings as b
import relative_action_run as old
from feature_rank import (ARMS,CONTEXT,Comparator,Recovery,config,choose,first,group,
                          objective,scores,select,waveform)
from fit import policy
from frozen_guide_run import FrozenStudy

RUN="20261218-phase1-iq-feature-rank-wisig-lora-m64-r108"
SHARDS=old.SHARDS


def metadata(side,key):
    m=old.metadata(side,old.ARMS[0])
    return dict(m,stage=key,origin=first(key),shared_prediction=first(key),**config(key),
                context_bank=(b.RUNS/RUN/side).as_posix(),
                updates=old.UPDATES if key==first(key) else 0)


def assemble(side,key):
    source=old.assemble(side)
    net=Recovery(key,b.N[side])
    net.library=source.library
    net.avp=source.avp
    net.srk=source.srk
    return net.eval().requires_grad_(False)


@torch.no_grad()
def prepare(side,index,smoke=False):
    folder=b.RUNS/old.RUN/side/f"shard{index}.pt"
    stored=torch.load(str(folder),map_location="cpu",weights_only=True,mmap=True)
    if stored["index"]!=index or stored["meta"]!=old.metadata(side,old.ARMS[0]):
        raise ValueError("Wrong feature target bank")
    features,_,info,indices=stored["data"]
    model=assemble(side,ARMS[-8]).cuda()
    dsp=model.library.original.dsp
    chunks=[]
    n=0
    for _,y,_,key,last in old.pool.source_batches(side,index,sampler=old.fresh,draw=old.DRAW):
        sl=slice(n,n+len(y))
        if not torch.equal(key.cpu(),info[sl]):
            raise ValueError("Observation order differs")
        z=model.library.base.baseline(y)
        signal=waveform(dsp,y,z)
        if not signal.isfinite().all() or signal.shape!=(len(y),CONTEXT):
            raise FloatingPointError("Invalid local signal")
        if smoke:
            ref,exact,_=b.get_reader(side)
            guard=FrozenStudy("FG04")
            guard.begin_reader(ref)
            _,_,x,anchor=model.measure(y)
            torch.testing.assert_close(x,features[sl].cuda(),rtol=.001,atol=.001)
            torch.testing.assert_close(anchor,indices[sl].cuda())
            for lead in (ARMS[0],ARMS[-8]):
                model.head.signal=config(lead)["signal"]
                whole=model.proposals(y[:6])
                for arm in group(lead):
                    model.key=arm
                    out=choose(arm,*whole)[0]
                    if not b.forward(ref,exact(out),side)[0].isfinite().all():
                        raise ValueError("Nonfinite native reader output")
                    if arm in (lead,group(lead)[-1]):
                        torch.testing.assert_close(out[:1],model(y[:1]),atol=.001,rtol=.001)
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        chunks.append(signal.cpu())
        n+=len(y)
        if n==len(y) or n%1000==0:
            print("CONTEXT_BANK",side,index,n,flush=True)
    if n!=10000:
        raise ValueError("Short signal replay")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),info=info,signal=torch.cat(chunks)),f)


def bank(side):
    banks,counts=old.bank(side)
    out=[]
    for i,d in enumerate(banks):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]) or not torch.equal(q["info"],d[2]):
            raise ValueError("Different source rows, draw or signal calibration")
        out.append((*d,q["signal"]))
    return out,counts


def fit(side,lead):
    banks,counts=bank(side)
    cfg=config(lead)
    net,hist,secs=old.optimize(side,lead,banks,counts,cfg,
               factory=lambda: Comparator(cfg["signal"]),loss_fn=objective)
    diag=old.validate(net,banks,lead,group=group,config=config,utility=scores,select=select)
    old.freeze(side,lead,assemble(side,lead),net,hist,secs,diag,counts,
               run_id=RUN,group=group,metadata=metadata)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Not an owner")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        old.predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=partial(old.evaluate,config=config,select=select,choose=choose),
                  summarize=old.stats,held_evaluator=partial(old.prev.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
