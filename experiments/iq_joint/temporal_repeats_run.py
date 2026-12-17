"""Repeat the entire temporal critic design at two independent optimization seeds."""
import sys

import bindings as b
from fit import policy,load
from measure_run import predict_native
from panel import TEMPORAL_REPEATS as ARMS
import supported_repeats_run as reference
import temporal_critic_run as parent

RUN="20261217-phase1-iq-temporal-repeats-wisig-lora-m44-r73"


def origin(key):
    if key not in ARMS:
        raise ValueError("Unknown replicate")
    return parent.origin(key[:-1])+key[-1]


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    first=origin(key)
    root=reference.RUN if first.startswith("PV1") else RUN
    return dict(parent.metadata(side,key[:-1]),stage=key,origin=first,seed=reference.SEEDS[key[-1]],
                fit_source=(b.RUNS/root/side/first/"final.pt").as_posix())


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return parent.smoke(side)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        previous=None
        if meta["reused"]:
            first=meta["origin"]
            previous=reference.metadata(side,first) if first.startswith("PV1") else metadata(side,first)
        parent.fit_or_bind(side,key[:-1],out,meta,previous)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong side, seed, source or rule")
        net=load(out/"final.pt",parent.CriticInverse(key[:-1],b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unauthorized phase or score location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
