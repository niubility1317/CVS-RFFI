"""DRIFT LoRa source balance with a retained receiver classification loss."""
from . import native_iq_drift_pl025 as baseline
from . import native_iq_drift_raw as runner

RUN = "20261206-phase1-lora-drift-rxce05-pl025-s2026092702-r16"


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.RX_CE_WEIGHT = .5


if __name__ == "__main__":
    configure()
    runner.main()
