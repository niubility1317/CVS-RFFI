"""Two independent repeats of every preregistered TWP training and output rule."""
import sys
from functools import partial
import bindings as b
import twin_policy_run as base
from panel import TWIN_REPEAT_ARMS as ARMS
from fit import policy
from motion_field_run import predict_group

RUN="20261218-phase1-iq-twin-repeats-wisig-lora-m128-r124"
SEEDS=(2026123133,2026123134)


def mapping(key):
    seed,rule=divmod(ARMS.index(key),len(base.ARMS))
    return SEEDS[seed],base.ARMS[rule]


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def metadata(side,key):
    seed,rule=mapping(key)
    return dict(base.metadata(side,rule),seed=seed,stage=key,origin=first(key),
                shared_prediction=first(key),template=rule)


def factory(key,n):
    return base.Recovery(mapping(key)[1],n)


def choose(key,*parts):
    return base.choose(mapping(key)[1],*parts)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return base.prepare(side,0,True)
    seed,rule=mapping(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if first(key)!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        return base.fit(side,rule,seed=seed,destination=RUN,outputs=group(key),definition=metadata)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),factory,
                   evaluator=partial(base.old.native.fixed.evaluate,selector=choose),
                   summarize=base.old.native.stats,
                   held_evaluator=partial(base.old.native.fixed.old.held_group,selector=choose))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
