"""Two independent repeats of the matched 600-packet control and all expanded training conditions."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
import bindings as b
import packet_diversity_run as base
import anchor_state_run as control
from panel import DIVERSITY_REPEAT_ARMS as ARMS
from fit import load,policy
from motion_field_run import predict_group

RUN="20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129"
SEEDS=(2026123133,2026123134)
TEMPLATES=(*base.ARMS,*control.ARMS[16:24])


def mapping(key):
    seed,rule=divmod(ARMS.index(key),len(TEMPLATES))
    return SEEDS[seed],TEMPLATES[rule]


def source(rule):
    return base if rule in base.ARMS else control


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def metadata(side,key):
    seed,rule=mapping(key)
    return dict(source(rule).metadata(side,rule),seed=seed,stage=key,origin=first(key),
                shared_prediction=first(key),template=rule)


def factory(key,n):
    rule=mapping(key)[1]
    return source(rule).Recovery(rule,n)


def choose(key,*parts):
    rule=mapping(key)[1]
    return source(rule).choose(rule,*parts)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        base.smoke(side)
        # Exercise one real optimizer update and the replica-specific export path.
        for lead in (ARMS[24],ARMS[-8]):
            seed,rule=mapping(lead)
            with TemporaryDirectory() as scratch:
                folder=Path(scratch)/side/lead
                folder.mkdir(parents=True)
                def trial(dataset,output):
                    return dict(metadata(dataset,output),steps=1,updates=1,epochs=1)
                source(rule).fit(side,rule,seed=seed,destination=scratch,output_keys=(lead,),
                         definition=trial,probe=True)
                info=b.read(folder/"frozen.json")
                if info["seed"]!=seed or info["stage"]!=lead or len(info["history"])!=1:
                    raise ValueError("Wrong replica round trip")
                load(folder/"final.pt",factory(lead,b.N[side]))
        print("REPLICA_EXPORT_PASS",side,flush=True)
        return
    seed,rule=mapping(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if first(key)!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        return source(rule).fit(side,rule,seed=seed,destination=RUN,output_keys=group(key),definition=metadata)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),factory,
                   evaluator=partial(base.old.old.native.fixed.evaluate,selector=choose),
                   summarize=base.old.old.native.stats,
                   held_evaluator=partial(base.old.old.native.fixed.old.held_group,selector=choose))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
