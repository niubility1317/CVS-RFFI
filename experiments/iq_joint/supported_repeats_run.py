"""Reproduce every supported repair with two additional learner and ordering seeds."""
import sys
import bindings as b
from fit import policy,load
from measure_run import predict_native
from panel import SUPPORTED_REPEATS as ARMS
import supported_repair_run as parent

RUN="20261217-phase1-iq-supported-repeats-wisig-lora-m32-r70"
SEEDS={"B":2026121902,"C":2026121903}


def metadata(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unknown matched replicate")
    return dict(parent.metadata(side,key[:-1]),stage=key,seed=SEEDS[key[-1]])


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    if stage=="smoke":
        return parent.smoke(side)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        parent.train(side,key[:-1],out,seed=meta["seed"],replicate=key)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong seed or source for the frozen replicate")
        model=parent.ValueInverse(key[:-1],b.N[side])
        net=load(out/"final.pt",model).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unknown stage or unauthorized score")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
