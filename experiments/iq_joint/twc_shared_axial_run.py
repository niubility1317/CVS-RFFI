"""Train tied axial editors on same-side TWC3 replay, freeze, predict and score."""
import sys
from functools import partial

import bindings as b
import twc_shared_axial as q
import twc_timing_run as timing
import twc_periodic_run as prev
from fit import load,policy
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS/"20261222-phase1-twc3-shared-axial-wisig-lora-m24-r01"
SEED,STEPS = prev.SEED,prev.STEPS
PARAMS = {(48,96,2):578139,(96,96,2):720315,(48,48,2):467835,(48,96,3):578267}


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown dataset or student")
    return dict(side=side,key=k,parent=str(prev.coded.ROOT/side/"TWC3"/"final.pt"),
                parent_key="TWC3",recipe=list(q.CONFIG[k]),microbatches=2,seed=SEED,steps=STEPS,
                packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    spec = signature(side,k)
    count = PARAMS[q.CONFIG[k][:3]]
    if (any(obj.get(t)!=v for t,v in spec.items()) or obj["parameters"]!=count
            or obj["real_scalars"]!=count+{"wisig":152160,"lora":168576}[side]):
        raise ValueError("Wrong teacher, dataset, geometry or budget")


def restore(side,k):
    folder = ROOT/side/k
    validate(side,k,b.read(folder/"frozen.json"))
    return load(folder/"final.pt",q.SharedAxial(k,b.N[side])).eval().requires_grad_(False)


def tasks():
    return timing.tasks(root=ROOT,keys=q.KEYS)


def required(stage,side):
    if stage=="prepare":
        return 8700 if side=="lora" else 3100
    if stage=="predict":
        return 4800 if side=="lora" else 3000
    reserved = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(4800 if side=="lora" else 2200,int(reserved*1.12)+850)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"twc_shared_axial_run.py","twc_shared_axial_run.py",set,
                 partial(prev.gpu_choices,budget=required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                timing.prepare(side,root=ROOT,recipe=q,factory=q.SharedAxial,
                               metadata=signature,check=validate)
            elif mode=="fit":
                prev.fit(side,key,root=ROOT,factory=q.SharedAxial,recipe=q,with_modes=True,
                         accumulate=q.accumulate,signature=signature,validate=validate)
            elif mode=="predict":
                prev.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Unknown operation")
