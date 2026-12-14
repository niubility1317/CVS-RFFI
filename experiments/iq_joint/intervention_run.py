"""Sample paired source views during training. Use C3 unchanged at prediction."""
from types import SimpleNamespace
from intervention import RUN, ARMS, SEED, STEPS, Intervened, intervention_loss, pair_views
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Intervened, loss=intervention_loss, sample=pair_views,
                         exposures=1))
