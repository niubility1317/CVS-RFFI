"""CUDA-graph training only. Predict with the same ordinary single-packet model."""
from types import SimpleNamespace
import sys
import numpy as np
import bindings as b
from graph_fit import RUN, ARMS, FAMILY, SEEDS
from intervention import pair_views
from many import Many, Balanced, LONG_STEPS, many_loss
from replication_run import origin
from refine_run import main


def recipe(side,arm,*,training):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Unexpected graph training row")
    parent,seed = SEEDS[arm[:2]]
    sample = pair_views
    if training:
        src = origin(side,parent)[0]
        mates = np.load(src/"mate.npy",allow_pickle=False)
        sample = Balanced(mates,b.ROLES[side][0],side,True,seed=seed)
    return SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=seed,STEPS=LONG_STEPS[side],
                           parent=lambda domain:origin(domain,parent),
                           model=lambda key:Many(FAMILY[key]),loss=many_loss,
                           sample=sample,exposures=1,graph=True)


if __name__=="__main__":
    stage,side = sys.argv[1:3]
    arm = ARMS[-1] if stage=="smoke" else sys.argv[3]
    main(recipe(side,arm,training=stage=="train"))
