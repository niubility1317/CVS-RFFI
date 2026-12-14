"""Within-domain S3 continuation with repeat-based innovations and margin supervision."""
from types import SimpleNamespace
from repeat_fusion import RUN, ARMS, SEED, STEPS, Repeated, repeat_loss
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Repeated, loss=repeat_loss, exposures=1))
