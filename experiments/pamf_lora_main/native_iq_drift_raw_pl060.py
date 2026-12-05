"""DRIFT raw separation with source-calibrated ordinary PL and longer training."""
from . import native_iq_drift_raw as original
from . import native_iq_train as train

RUN = "20261205-phase1-lora-drift-raw-pl060-e200-s2026092702-r09"
SEPARATION_WEIGHT = .0002
PL_THRESHOLD = .6
BUDGET = (200, 32, .0001, 1)


def configure():
    original.RUN = RUN
    original.SEPARATION_WEIGHT = SEPARATION_WEIGHT
    original.BUDGET = BUDGET
    train.THRESHOLD = PL_THRESHOLD


if __name__ == "__main__":
    configure()
    original.main()
