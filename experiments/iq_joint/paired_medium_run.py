"""Fixed half-schedule repetitions, retaining native single-packet test behavior."""
import sys
from types import SimpleNamespace
import numpy as np
import bindings as b
from paired_medium import RUN, SEEDS, FAMILY, ARMS
from medium import SixScenes, STEPS, model, loss
from intervention import pair_views
from replication_run import origin
from refine_run import main


def recipe(side,arm,*,training):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Unexpected medium replication")
    parent,seed = SEEDS[arm[:2]]
    sample = pair_views
    if training:
        src = origin(side,parent)[0]
        mates = np.load(src/"mate.npy",allow_pickle=False)
        sample = SixScenes(mates,b.ROLES[side][0],side,True,seed=seed)
    return SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=seed,STEPS=STEPS[side],
                           parent=lambda domain:origin(domain,parent),
                           model=lambda key:model(FAMILY[key]),
                           loss=lambda net,key,*args:loss(net,FAMILY[key],*args),
                           sample=sample,exposures=1,graph=True,backup_every=4000)


if __name__=="__main__":
    stage,side = sys.argv[1:3]
    arm = ARMS[-1] if stage=="smoke" else sys.argv[3]
    main(recipe(side,arm,training=stage=="train"))
