"""Use only validated same-domain S3 sources and the frozen original reader."""
from types import SimpleNamespace
from aperture import RUN, ARMS, SEED, STEPS, Aperture
from repeat_fusion import repeat_loss
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=Aperture, loss=repeat_loss, exposures=1))
