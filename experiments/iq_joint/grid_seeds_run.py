"""Replicate N1 and N2 under blinded, matched physical packet schedules."""
from types import SimpleNamespace
import sys
import numpy as np
import bindings as b
from grid_seeds import RUN, SEEDS, ARMS
from intervention import pair_views, STEPS
from many import Many, Balanced, many_loss
from replication_run import origin
from refine_run import main


def recipe(side, arm, *, training):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Unexpected seed, side or treatment")
    parent,seed = SEEDS[arm[:2]]
    sample = pair_views
    if training:
        src = origin(side,parent)[0]
        mates = np.load(src/"mate.npy",allow_pickle=False)
        sample = Balanced(mates,b.ROLES[side][0],side,arm.endswith("2"),seed=seed)
    return SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=seed,STEPS=STEPS,
                           parent=lambda domain:origin(domain,parent),
                           model=lambda key:Many("N"+key[-1]),loss=many_loss,
                           sample=sample,exposures=1)


if __name__=="__main__":
    stage,side = sys.argv[1:3]
    arm = ARMS[-1] if stage=="smoke" else sys.argv[3]
    main(recipe(side,arm,training=stage=="train"))
