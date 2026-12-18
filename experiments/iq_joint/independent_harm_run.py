"""Separate proposal and protection fits on previously measured training-source interventions."""
import sys
from functools import partial
import torch
import bindings as b
import relative_action_run as old
import feature_rank_run as replay
from independent_harm import (ARMS,Recovery,Comparator,group,first,config,
                              objective,scores,select,choose)
from fit import policy
from frozen_guide_run import FrozenStudy


RUN="20261218-phase1-iq-independent-harm-wisig-lora-m96-r109"


def metadata(side,key):
    m=old.metadata(side,old.ARMS[0])
    return dict(m,stage=key,origin=first(key),shared_prediction=first(key),**config(key),
                context_bank=(b.RUNS/replay.RUN/side).as_posix(),
                updates=old.UPDATES if key==first(key) else 0)


def assemble(side,key):
    anchor=old.assemble(side)
    model=Recovery(key,b.N[side])
    model.library=anchor.library
    model.avp=anchor.avp
    model.srk=anchor.srk
    return model.eval().requires_grad_(False)


def clip(net):
    # A large gradient in one tower cannot attenuate the other tower's update.
    old.clip_folds(net.opportunity)
    old.clip_folds(net.protector)


@torch.no_grad()
def smoke(side):
    banks,_=replay.bank(side)
    x,_,info,refs,context=banks[0]
    _,y,_,key,_=next(old.pool.source_batches(side,0,sampler=old.fresh,draw=old.DRAW))
    if not torch.equal(key.cpu(),info[:len(y)]):
        raise ValueError("Different source draw")
    model=assemble(side,ARMS[0]).cuda()
    z,_,measured,anchor=model.measure(y)
    torch.testing.assert_close(x[:len(y)].cuda(),measured,atol=.001,rtol=.001)
    torch.testing.assert_close(refs[:len(y)].cuda(),anchor)
    torch.testing.assert_close(replay.waveform(model.library.original.dsp,y,z),context[:len(y)].cuda(),
                               atol=.001,rtol=.001)
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    for lead in (ARMS[0],ARMS[-12]):
        model.head.signal=config(lead)["signal"]
        parts=model.proposals(y[:6])
        for arm in group(lead):
            model.key=arm
            out=choose(arm,*parts)[0]
            if not b.forward(ref,exact(out),side)[0].isfinite().all():
                raise ValueError("Invalid risk output")
            if arm in (lead,group(lead)[-1]):
                torch.testing.assert_close(model(y[:1]),out[:1],atol=.001,rtol=.001)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,lead):
    banks,counts=replay.bank(side)
    cfg=config(lead)
    net,hist,secs=old.optimize(side,lead,banks,counts,cfg,
                       factory=lambda: Comparator(cfg["signal"]),loss_fn=objective,clip=clip)
    diag=old.validate(net,banks,lead,group=group,config=config,utility=scores,select=select)
    old.freeze(side,lead,assemble(side,lead),net,hist,secs,diag,counts,
               run_id=RUN,group=group,metadata=metadata)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return smoke(side)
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
