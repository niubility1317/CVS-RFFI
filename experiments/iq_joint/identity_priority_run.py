"""Paired per-observation identity priority, on the unchanged r92/r93 source banks."""
import sys
import torch
import bindings as b
import identity_repair_run as previous
from identity_priority import ARMS,first,config,Recovery,Editor,step
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from sample_field_run import paired_order
from fit import policy,export

RUN="20261218-phase1-iq-identity-priority-wisig-lora-m16-r94"
FIELDS=("physical","identity","physical_norm","identity_norm","active","conflict","adverse","relative_edit")


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    m=previous.metadata(side,previous.ARMS[4])
    return dict(m,stage=key,origin=key,shared_prediction=key,**config(key))


def smoke(side):
    banks,_=previous.bank(side)
    data=banks[0]
    x,y,_,info,_=next(previous.old.pool.source_batches(side,0,sampler=previous.old.fresh,draw=previous.old.DRAW))
    if not torch.equal(info.cpu(),data[2][:len(x)]):
        raise ValueError("Wrong smoke draw")
    model=Recovery(ARMS[-1],b.N[side])
    model.base=previous.orig.assemble(side,"NRE0")
    model=model.eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    tap=FrozenReadout(side,ref)
    with torch.no_grad():
        z=(data[0][:len(y),1]*data[1][:len(y)]).cuda()
        torch.testing.assert_close(model(y),z,atol=2.e-5,rtol=2.e-5)
    ix=next(iter(paired_order(data[2],torch.Generator().manual_seed(previous.SEED))))
    for key in (ARMS[1],ARMS[3],ARMS[-1]):
        head=Editor(key).cuda()
        stats=step(head,data,ix,config(key),tap,project)
        if not stats.isfinite().all() or not stats[3]>0 or not stats[6]==0:
            raise ValueError("Invalid projected identity update")
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
    tap.close()
    guard.end_reader(ref)
    with torch.no_grad():
        for branch in model.head.out:
            branch[-1].weight.normal_(0,.01)
        out=model(y)
        torch.testing.assert_close(model(y[:1]),out[:1],atol=5.e-4,rtol=5.e-4)
        if not b.forward(ref,exact(out),side)[0].isfinite().all():
            raise ValueError("Nonfinite readout")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,key):
    cfg=config(key)
    banks,counts=previous.bank(side)
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    tap=FrozenReadout(side,ref)
    net,history,elapsed,peak=previous.optimize(banks,side,key,lambda:Editor(key),step,cfg,tap,project)
    tap.close()
    guard.end_reader(ref)
    model=Recovery(key,b.N[side])
    model.base=previous.orig.assemble(side,"NRE0")
    model.head=net.cpu()
    dest=b.RUNS/RUN/side/key
    b.save(dest/"coverage.json",counts)
    export(dest/"final.pt",model)
    b.save(dest/"frozen.json",dict(metadata(side,key),history=history,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in net.parameters()),peak_MiB=peak,seconds=elapsed))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return smoke(side)
    first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,(key,),b.RUNS/RUN/side,metadata,(key,),Recovery,
                      evaluator=previous.evaluate,summarize=previous.stats,held_evaluator=previous.held_group)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
