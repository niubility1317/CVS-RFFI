"""Bind two frozen same-side predictors to one shared waveform generator."""
import sys
from functools import partial
import torch
import bindings as b
import packet_diversity_run as fixed
import noise_rotation_run as replay
from branch_calibration import ARMS,Recovery,first,group,choose,mapping
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import load,export,policy

RUN="20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131"
evaluate=partial(replay.old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    template,rule=mapping(key)
    base=replay.metadata(side,template)
    inputs=[(b.RUNS/q.RUN/side/k/"final.pt").as_posix()
            for q,k in ((fixed,"PDV0"),(replay,template))]
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                sources=[*base["sources"],*inputs],template=template,rule=rule,
                updates=0,epochs=0,steps=0,g_updated=False,upstream_steps=[2400,2400])


def branch(side,module,arm):
    root=b.RUNS/module.RUN/side/arm
    meta=b.read(root/"frozen.json")
    if any(meta[k]!=v for k,v in module.metadata(side,arm).items()):
        raise ValueError("Incompatible parent")
    if meta['updates']!=2400 or any(meta[k] for k in ("U_label_reads","target_reads","f_updated")):
        raise ValueError("Wrong data or freeze point")
    return load(root/"final.pt",module.Recovery(arm,b.N[side])).eval().requires_grad_(False)


def shared(original,current):
    for name in ("parent","natural","hard"):
        a=getattr(original,name).state_dict()
        other=getattr(current,name).state_dict()
        if a.keys()!=other.keys() or any(not torch.equal(t,other[k]) for k,t in a.items()):
            raise ValueError("Different physical waveform generator")
    if not torch.equal(original.head.constant,current.head.constant):
        raise ValueError("Different receiver prior")


def assemble(side,key):
    model=Recovery(key,b.N[side])
    old=branch(side,fixed,"PDV0")
    new=branch(side,replay,mapping(key)[0])
    shared(old,new)
    model.parent=old.parent
    model.natural=old.natural
    model.hard=old.hard
    model.fixed=old.head
    model.head=new.head
    return model.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side):
    model=assemble(side,ARMS[24]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    _,y,_,_=next(fixed.old.batches(side,0))
    parts=model.proposals(y)
    for key in group(ARMS[24]):
        model.key=key
        with torch.inference_mode():
            torch.testing.assert_close(model(y[:1]),choose(key,*parts)[0][:1],
                                       atol=.001,rtol=.001)
    results,_=evaluate(model,group(ARMS[24]),y,ref,exact,side)
    if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
        raise ValueError("Missing readout")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def bind(side,key):
    model=assemble(side,key)
    total=sum(p.numel() for p in model.parameters())
    counts={}
    for module,arm in [(fixed,"PDV0"),(replay,mapping(key)[0])]:
        counts[arm]=b.read(b.RUNS/module.RUN/side/arm/"coverage.json")
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        export(dest/"final.pt",model)
        b.save(dest/"coverage.json",counts)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=[],fields=[],
               params=total,trainable=0,seconds=0.,peak_MiB=0))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Group leader only")
    if stage=="bind":
        return bind(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=replay.old.old.native.stats,
                  held_evaluator=partial(replay.old.old.native.fixed.old.held_group,selector=choose))
    raise ValueError("Frozen inference and independent scoring only")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
