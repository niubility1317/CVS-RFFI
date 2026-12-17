"""Independent seed pairs for all geometry rules. No target-driven policy selection."""
import sys
import torch
import bindings as b
import coordinate_fusion_run as original
import local_step_run as ls
import rank_repeats_run as pr
from coordinate_fusion import Recovery,blend,origin,LOCAL
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from panel import COORDINATE_REPEATS as ARMS

RUN="20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84"
SEEDS={"B":2026122403,"C":2026122404}
FITS=tuple(k+d for d in SEEDS for k in LOCAL)


def first(key):
    if key not in ARMS:
        raise ValueError("Invalid fusion replicate")
    return original.first(key[:-1])+key[-1]


def group(key):
    first(key)
    return tuple(k+key[-1] for k in original.group(key[:-1]))


def fit_metadata(side,k):
    if k not in FITS:
        raise ValueError("Mismatched calibration replicate")
    return dict(ls.metadata(side,k[:-1]),stage=k,seed=SEEDS[k[-1]],origin=k,shared_prediction=k)


def metadata(side,key):
    lead=first(key)
    suffix=key[-1]
    base=original.metadata(side,key[:-1])
    sources=[(b.RUNS/RUN/side/(k+suffix)/"final.pt").as_posix() for k in LOCAL]
    if origin(key[:-1]):
        sources.append((b.RUNS/pr.RUN/side/(origin(key[:-1])+suffix)/"final.pt").as_posix())
    return dict(base,stage=key,origin=lead,shared_prediction=lead,sources=sources,seed=SEEDS[suffix],
                rank_seed=pr.SEEDS[suffix] if origin(key[:-1]) else None)


def rank_model(side,which):
    root=b.RUNS/pr.RUN/side/which
    cfg=b.read(root/"frozen.json")
    if any(cfg.get(k)!=v for k,v in pr.metadata(side,which).items()):
        raise ValueError("Mismatched ranking seed")
    return load(root/"final.pt",pr.parent.Recovery(which[:-1],b.N[side])).eval().requires_grad_(False)


def assemble(side,lead,*,smoke=False):
    suffix=lead[-1]
    net=Recovery(lead[:-1],b.N[side])
    if net.pr:
        rank=rank_model(side,net.pr+suffix)
        net.spectral=rank.pool
        net.rank=rank.head
        base=net.spectral.base
    else:
        base=net.anchor=ls.native_model(side,"TC1",b.RUNS/ls.fp.TC)
    state=base.state_dict()
    for i,k in enumerate(LOCAL):
        if smoke:
            model=ls.native_model(side,k,b.RUNS/ls.RUN)
        else:
            key=k+suffix
            folder=b.RUNS/RUN/side/key
            actual=b.read(folder/"frozen.json")
            if any(actual.get(n)!=v for n,v in fit_metadata(side,key).items()):
                raise ValueError("Mismatched detail calibration seed")
            model=load(folder/"final.pt",ls.Recovery(k,b.N[side])).eval().requires_grad_(False)
        if any(not torch.equal(v,state[n]) for n,v in model.pool.base.state_dict().items()):
            raise ValueError("Different temporal anchor")
        if i==0:
            net.edits=model.pool.edits
            same=net.edits.state_dict()
        elif any(not torch.equal(v,same[n]) for n,v in model.pool.edits.state_dict().items()):
            raise ValueError("Different local editors")
        net.heads[i]=model.trust
    return net.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side):
    y=b.tensor(ls.training_bank(side,b.source_parent(side))[:5,1])
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    for key in ("CFX0B","CFX12C"):
        net=assemble(side,key,smoke=True).cuda()
        parts=net.components(y)
        for name in group(key):
            net.key=name[:-1]
            z=blend(net.key,*parts)
            torch.testing.assert_close(z,net(y),rtol=0,atol=0)
            torch.testing.assert_close(z[:1],net(y[:1]),atol=5.e-5,rtol=3.e-4)
            if not b.forward(ref,exact(z),side)[0].isfinite().all():
                raise ValueError("Invalid same-side output")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong data side")
    if stage=="smoke":
        return smoke(side)
    folder=b.RUNS/RUN/side
    if stage=="fit":
        m=fit_metadata(side,key)
        return ls.fit_group(side,[key],folder,ls.bank(side),fit_metadata,key[:-1],seed=m["seed"])
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(folder/key,side,key)
    if first(key)!=key:
        raise ValueError("Only the matching group owner can run")
    if stage=="bind":
        net=assemble(side,key)
        for arm in group(key):
            out=folder/arm
            export(out/"final.pt",net)
            b.save(out/"frozen.json",dict(metadata(side,arm),seconds=0.,peak_MiB=0,trainable=0,
                                          params=sum(p.numel() for p in net.parameters())))
            print("BOUND",side,arm,flush=True)
    elif stage=="predict":
        original.predict_group(side,folder,group(key),[k[:-1] for k in group(key)],metadata)
    else:
        raise ValueError("Invalid operation or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
