"""Matched source continuation for a 2 x 2 study and one larger multiscale network."""
from types import SimpleNamespace
import sys
import numpy as np
import bindings as b
from many import RUN, ARMS, EXPANDED, LONG, LONG_STEPS, SEED, Balanced, Many, many_loss
from intervention import pair_views
from refine_run import main


if __name__ == "__main__":
    stage,side = sys.argv[1:3]
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="expand":
        from many_render import prepare
        prepare(side)
    else:
        arm = sys.argv[3] if stage!="smoke" else "N5"
        if arm not in ARMS:
            raise ValueError(arm)
        sample = pair_views
        if stage=="train":
            src = b.source_parent(side)
            sample = Balanced(np.load(src/"mate.npy",allow_pickle=False), b.ROLES[side][0],
                              side,arm in EXPANDED)
        main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED,
             STEPS=LONG_STEPS[side] if arm in LONG else 4000,
             model=Many,loss=many_loss,sample=sample,exposures=1))
