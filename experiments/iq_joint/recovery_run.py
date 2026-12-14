"""Matched E1/E3 continuations. The extra teacher decisions are source-only."""
from types import SimpleNamespace
from recovery import RUN, ARMS, SEED, STEPS, Recovery, recovery_loss
from intervention import pair_views
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Recovery, loss=recovery_loss, sample=pair_views,
                         exposures=1))
