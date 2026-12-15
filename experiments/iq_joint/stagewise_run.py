"""Train one independent early S3 and four matched N5 continuations per side."""
import sys
from types import SimpleNamespace
import numpy as np
import bindings as b
import measurement
import measure_run
import refine_run
from fit import load, policy
from many import SEED, LONG_STEPS, Many, Balanced
from stagewise import RUN, ARMS, EARLY, LATE, EarlyViews, loss


def early_parent(side):
    src = b.source_parent(side)
    folder = b.RUNS/RUN/side/"G0"
    meta = b.read(folder/"frozen.json")
    measure_run.validate_source(side,"G0",meta)
    if (meta["teacher"] is not True or meta["reader_seed"]!=
            {"wisig":2026092701,"lora":2026092702}[side] or meta["parent"] is not None):
        raise ValueError("Incompatible early-stage checkpoint")
    return src,folder


def recipe(side,arm,*,training):
    if side not in b.SIDES or arm not in ARMS[1:]:
        raise ValueError("Unexpected continuation")
    parent = early_parent if arm in EARLY else refine_run.parent
    sample = None
    if training:
        src = parent(side)[0]
        sample = Balanced(np.load(src/"mate.npy",allow_pickle=False),b.ROLES[side][0],
                          side,arm in LATE)
    return SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=SEED,STEPS=LONG_STEPS[side],
                           parent=parent,model=lambda _:Many("N5"),loss=loss,
                           sample=sample,exposures=1)


def main(stage,side,arm=None):
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="smoke":
        # A real in-domain S3, the largest continuation, and the expanded source sampler.
        check = recipe(side,"G1",training=False)
        check.sample = EarlyViews(side)
        refine_run.smoke(side,check)
        return
    if arm not in ARMS:
        raise ValueError(arm)
    out = b.RUNS/RUN/side/arm
    if stage=="score" and side=="wisig":
        from score import score
        score(out,side,arm)
    elif stage=="train" and arm=="G0":
        measure_run.train(side,"S3",out,stage=arm,sampler=EarlyViews(side))
    elif stage=="predict" and arm=="G0":
        early_parent(side)
        net = load(out/"final.pt",measurement.NativeMeasurement("S3")).cuda().eval().requires_grad_(False)
        measure_run.predict_native(side,arm,out,net)
    elif stage=="train":
        refine_run.train(side,arm,out,recipe(side,arm,training=True))
    elif stage=="predict":
        refine_run.predict(side,arm,out,recipe(side,arm,training=False))
    else:
        raise ValueError(stage)


if __name__=="__main__":
    policy()
    main(*sys.argv[1:])
