"""DRIFT LoRa raw separation with source-balanced ordinary PL."""
from . import native_iq_drift_raw as runner
from . import native_iq_train as train

RUN = "20261206-phase1-lora-drift-raw-pl025-s2026092702-r12"
BUDGET = (200, 32, .0001, 1)


def configure():
    runner.RUN = RUN
    runner.BUDGET = BUDGET
    runner.SEPARATION_WEIGHT = .0002
    runner.PL_WEIGHT = .25
    train.THRESHOLD = .6


if __name__ == "__main__":
    configure()
    runner.main()
