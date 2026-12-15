"""Same S3, sample sequence and N5 optimizer, one sweep through all six environments."""
from types import SimpleNamespace
import sys
import numpy as np
import bindings as b
from intervention import pair_views, SEED
from medium import ARMS, RUN, STEPS, model, loss, SixScenes
from refine_run import main


if __name__=="__main__":
    stage,side = sys.argv[1:3]
    if side not in b.SIDES:
        raise ValueError(side)
    sample = pair_views
    if stage=="train":
        src = b.source_parent(side)
        mates = np.load(src/"mate.npy",allow_pickle=False)
        sample = SixScenes(mates,b.ROLES[side][0],side,True)
    main(SimpleNamespace(RUN=RUN,ARMS=ARMS,SEED=SEED,STEPS=STEPS[side],
                         model=model,loss=loss,sample=sample,exposures=1,graph=True))
