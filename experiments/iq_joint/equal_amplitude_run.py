"""Paired post-fit interventions separating correction length and direction, with no refit."""
import sys
from functools import partial
import torch
import numpy as np
import bindings as b
import native_detail as model
import native_detail_run as trained
from panel import EQUAL_AMPLITUDE_ARMS as ARMS
from fit import load,policy
from predict import decide
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from noise_response import energy

RUN="20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115"
RULES=("single_at_blend","blend_at_single","equal_support","rotate","time","frequency")


def first(key):
    return ARMS[ARMS.index(key)//6*6]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+6]


def origin(key):
    return model.ARMS[ARMS.index(first(key))]


def metadata(side,key):
    parent=origin(key)
    cfg=trained.metadata(side,parent)
    file=b.RUNS/trained.RUN/side/parent/"final.pt"
    return dict(cfg,stage=key,origin=first(key),shared_prediction=first(key),updates=0,
                sources=[*cfg["sources"],file.as_posix()],trained_origin=parent,
                rule=RULES[ARMS.index(key)%6])


def length(d):
    return energy(d).sqrt()


def matched(direction,target):
    # The comparison is in native complex IQ, before classifier preprocessing.
    norm=length(direction)
    goal=length(target)
    fallback=(norm==0)&(goal>0)
    edit=direction*(goal/norm.clamp_min(1.e-20))[:,None]
    return torch.where(fallback[:,None],target,edit),fallback


def choose(key,z,waves,scores):
    i=ARMS.index(key)%6
    src=model.group(origin(key))
    one=model.weights(src[2],scores)[:,model.START:]
    soft=model.weights(src[3],scores)[:,model.START:]
    a,b=soft.split(model.REGIONS,1)
    dual=(a.sum(1)>0)&(b.sum(1)>0)
    atoms=waves[:,model.START:]-z[:,None]
    def combine(w):
        return (w[:,:,None]*atoms).sum(1)
    single=combine(one)
    blend=combine(soft)
    target=single if i==1 else blend
    if i==0:
        direction=single
    elif i==1:
        direction=blend
    elif i==2:
        direction=combine((soft>0).to(soft))
    elif i==3:
        direction=combine(torch.cat((a.roll(4,1),b.roll(4,1)),1))
    else:
        choice=torch.cat((a,b*0),1) if i==4 else torch.cat((a*0,b),1)
        direction=combine(torch.where(dual[:,None],choice,soft))
    change,fallback=matched(direction,target)
    out=z+change
    scale=length(z).clamp_min(1.e-9)
    actual=length(out-z)/scale
    requested=length(target)/scale
    err=(actual-requested).abs()
    info=torch.stack((actual,requested,err,dual.float(),fallback.float(),
                      length(single)/scale,length(blend)/scale),1)
    return out,info


class Recovery(model.Recovery):
    def __init__(self,key,n):
        super().__init__(origin(key),n)
        self.key=key

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]


def lookup(side,key):
    parent=origin(key)
    folder=b.RUNS/trained.RUN/side/parent
    actual=b.read(folder/"frozen.json")
    if any(actual.get(k)!=v for k,v in trained.metadata(side,parent).items()):
        raise ValueError("Wrong source, teacher or prior")
    return folder,actual


def bind(side,lead):
    folder,meta=lookup(side,lead)
    for key in group(lead):
        target=b.RUNS/RUN/side/key
        (target/"final.pt").symlink_to(folder/"final.pt")
        b.save(target/"coverage.json",b.read(folder/"coverage.json"))
        b.save(target/"frozen.json",dict(metadata(side,key),seconds=0.,peak_MiB=0,
                    params=meta["params"],trainable=0,original_trainable=meta["trainable"]))
        print("FROZEN_REFERENCE",side,key,flush=True)


@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side):
    parts=net.proposals(y)
    raw=decide(ref,exact(y),side)
    values=[]
    details=[]
    for k in keys:
        output,info=choose(k,*parts)
        if (not torch.isfinite(output).all() or not torch.isfinite(info).all() or
                (info[:,2]>2.e-5*(1.+info[:,1])).any()):
            raise ValueError("Amplitude mismatch or nonfinite restoration")
        pred=decide(ref,exact(output),side)
        edit=length(output-y)/length(y).clamp_min(1.e-9)
        values.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
        details.append(info)
    return values,details


def stats(values):
    actual,goal,err,dual,fallback,single,blend=torch.cat(values).unbind(1)
    return dict(n=len(err),active=int((actual>1.e-6).sum()),above=int((actual>.012).sum()),
                max_error=float(err.max()),fallback=int(fallback.sum()),dual=int(dual.sum()),
                mean_target=float(goal.mean()),mean_actual=float(actual.mean()),
                mean_single=float(single.mean()),mean_blend=float(blend.mean()),
                p95=float(torch.quantile(actual,.95)),median=float(actual.median()))


@torch.no_grad()
def smoke(side):
    key=ARMS[12]
    folder,_=lookup(side,key)
    net=load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    source=trained.old.prior
    _,y,_,_,_=next(source.pool.source_batches(side,0,sampler=source.fresh,draw=source.DRAW))
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    parts=net.proposals(y)
    for k in group(key):
        out,info=choose(k,*parts)
        net.key=k
        with torch.inference_mode():
            torch.testing.assert_close(net(y[:1]),out[:1],atol=.001,rtol=.001)
        if not torch.isfinite(info).all():
            raise ValueError("Broken source edit")
    records,_=evaluate(net,group(key),y,ref,exact,side)
    if len(records)!=6 or any(q.shape!=(len(y),3) for q in records):
        raise ValueError("Invalid source readout")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if stage=="smoke":
        return smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Wrong owner")
    if stage=="bind":
        bind(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,held_evaluator=partial(
                          trained.old.held_group,selector=choose))
    else:
        raise ValueError("Unknown stage")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
