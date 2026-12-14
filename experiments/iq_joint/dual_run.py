"""Common within-domain continuation for matched two-filter corrections."""
from types import SimpleNamespace
from dual import RUN, ARMS, SEED, STEPS, Dual
from repeat_fusion import repeat_loss
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Dual, loss=repeat_loss, exposures=1))
