"""Source-balanced weight for DRIFT's unchanged raw separation formula."""
from . import native_iq_drift_raw as original

RUN = "20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06"
SEPARATION_WEIGHT = .0002


def configure():
    original.RUN = RUN
    original.SEPARATION_WEIGHT = SEPARATION_WEIGHT


if __name__ == "__main__":
    configure()
    original.main()
