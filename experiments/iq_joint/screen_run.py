"""Short identical-budget screen using all receivers and all seven views."""
import sys
from types import SimpleNamespace
import numpy as np
import bindings as b
from many import Balanced
from intervention import SEED, STEPS, pair_views, intervention_loss
from screen import RUN, ARMS, model, differential_loss
from refine_run import main


def loss(net, arm, ref, project, x, y, s, offset, side):
    penalty = differential_loss if arm in ("H2","H3") else None
    return intervention_loss(net,"E1",ref,project,x,y,s,offset,side,feature_penalty=penalty)


if __name__=="__main__":
    stage,side = sys.argv[1:3]
    sample = pair_views
    if stage=="train":
        src = b.source_parent(side)
        sample = Balanced(np.load(src/"mate.npy",allow_pickle=False),b.ROLES[side][0],side,True)
    main(SimpleNamespace(RUN=RUN,ARMS=ARMS,SEED=SEED,STEPS=STEPS,
                         model=model,loss=loss,sample=sample,exposures=1))
