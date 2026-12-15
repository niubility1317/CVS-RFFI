"""Matched paired-view experiments on post-alignment spectral innovations."""
from types import SimpleNamespace
from spectral import RUN, ARMS, SEED, STEPS, SpectralDual, spectral_loss
from intervention import pair_views
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=SpectralDual, loss=spectral_loss, sample=pair_views,
                         exposures=1))
