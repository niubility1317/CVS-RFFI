"""Calibrate on this side only, then train under the original matched J2 recipe."""
from types import SimpleNamespace
from profile_spectrum import RUN, ARMS, SEED, STEPS, ProfileDual, profile_loss, calibrate
from intervention import pair_views
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=ProfileDual, loss=profile_loss, sample=pair_views,
                         exposures=1, calibrate=calibrate))
