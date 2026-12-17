"""Paired repetitions of all sample response fields with independent same-side upstream fits."""
import sys
import bindings as b
import sample_field_run as original
import branch_replicas_run as measured
import coordinate_seeds_run as parents
from sample_field import Recovery
from panel import SAMPLE_FIELD_REPEATS as ARMS

RUN="20261217-phase1-iq-sample-replicas-wisig-lora-m48-r90"
SEEDS={"B":2026122802,"C":2026122803}
SHARDS=original.SHARDS


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown paired sample rule")
    return original.first(key[:-1])+key[-1]


def group(key):
    first(key)
    return tuple(k+key[-1] for k in original.group(key[:-1]))


def metadata(side,key):
    lead=first(key)
    suffix=key[-1]
    base=original.metadata(side,key[:-1])
    paths=[(b.RUNS/parents.RUN/side/f"CFX{j}{suffix}"/"final.pt").as_posix() for j in (1,5,9,13)]
    return dict(base,stage=key,origin=lead,seed=SEEDS[suffix],shared_prediction=lead,
                source_bank=(b.RUNS/measured.RUN/side).as_posix(),sources=paths,bank=(b.RUNS/RUN/side).as_posix(),replicate=suffix,
                local_seed=parents.SEEDS[suffix],rank_seed=parents.pr.SEEDS[suffix])


def prepare(side,suffix,i,smoke=False):
    if suffix not in SEEDS or i not in range(SHARDS):
        raise ValueError("Invalid seed or shard")
    original.prepare(side,i,smoke,suffix=suffix,upstream=parents.RUN,run_id=RUN,definition=metadata)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid source side")
    if stage=="smoke":
        for s in SEEDS:
            prepare(side,s,0,True)
        return
    if stage in [f"shard{s}{i}" for s in SEEDS for i in range(SHARDS)]:
        return prepare(side,stage[-2],int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if first(key)!=key:
        raise ValueError("Requires the lead of this exact pairing")
    suffix=key[-1]
    if stage=="train":
        original.fit(side,key[:-1],suffix=suffix,upstream=parents.RUN,run_id=RUN,
                     definition=metadata,seed=SEEDS[suffix])
    elif stage=="predict":
        original.mt.predict_group(side,group(key),b.RUNS/RUN/side,metadata,original.group(key[:-1]),
                                  Recovery,evaluator=original.evaluate,summarize=original.stats)
    else:
        raise ValueError("Wrong stage or scoring location")


if __name__=="__main__":
    original.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
