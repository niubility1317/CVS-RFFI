"""DRIFT raw-separation LoRa run with faster source optimization."""
from . import native_iq_drift_pl025 as baseline
from . import native_iq_drift_raw as runner

RUN = "20261206-phase1-lora-drift-raw-lr2-pl025-s2026092702-r14"
BUDGET = (200, 32, .0002, 1)


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.BUDGET = BUDGET


if __name__ == "__main__":
    configure()
    runner.main()
