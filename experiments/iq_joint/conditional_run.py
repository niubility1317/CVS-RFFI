"""Fixed matched-seed comparison with the existing A1/A3 rows."""
from types import SimpleNamespace
from conditional import RUN, ARMS, SEED, STEPS, Conditional
from repeat_fusion import repeat_loss
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Conditional, loss=repeat_loss, exposures=1))
