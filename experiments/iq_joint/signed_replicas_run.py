"""Repeat the complete conditional-risk matrix on the same frozen supervision banks."""
import sys
import bindings as b
import signed_risk_run as orig
from panel import SIGNED_RISK_REPEATS as ARMS
from fit import policy
from functools import partial
from motion_field_run import predict_group

RUN="20261218-phase1-iq-signed-replicas-wisig-lora-m64-r101"
SEEDS={"B":2026123114,"C":2026123115}


def first(key):
    if key not in ARMS:
        raise ValueError("Not a registered seed repetition")
    return orig.first(key[:-1])+key[-1]


def metadata(side,key):
    lead=first(key)
    m=orig.metadata(side,key[:-1])
    return dict(m,stage=key,origin=lead,shared_prediction=lead,seed=SEEDS[key[-1]])


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return orig.smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Paired output is not a fit or prediction owner")
    suffix=lead[-1]
    if stage=="train":
        orig.fit(side,key[:-1],seed=SEEDS[suffix],run_id=RUN,definition=metadata,suffix=suffix)
    elif stage=="predict":
        rules=orig.group(key[:-1])
        keys=tuple(k+suffix for k in rules)
        predict_group(side,keys,b.RUNS/RUN/side,metadata,rules,orig.Recovery,
                      evaluator=partial(orig.old.evaluate,selector=orig.choose),summarize=orig.old.stats,
                      held_evaluator=partial(orig.old.held_group,selector=orig.choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
