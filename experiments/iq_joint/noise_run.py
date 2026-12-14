"""Run one preregistered paired-noise row using the native S3 continuation protocol."""
from types import SimpleNamespace
from paired_noise import RUN, ARMS, SEED, STEPS, EXPOSURES, PairedNoise, paired_loss
from refine_run import main


if __name__ == "__main__":
    main(SimpleNamespace(RUN=RUN, ARMS=ARMS, SEED=SEED, STEPS=STEPS,
                         model=PairedNoise, loss=paired_loss, exposures=EXPOSURES))
