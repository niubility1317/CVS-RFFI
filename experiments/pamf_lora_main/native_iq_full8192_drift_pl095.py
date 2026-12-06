"""DRIFT full-packet LoRa with ordinary PL confidence 0.95."""
from . import native_iq_full8192_drift as parent
from . import native_iq_drift_raw as runner
from . import native_iq_train as train

RUN = "20261206-phase1-lora-drift-full8192-pl095-s2026092702-r02"


def configure():
    parent.configure()
    runner.RUN = RUN
    train.THRESHOLD = .95
    original = runner.job_config

    def job_config(runtime, kind):
        config = original(runtime, kind)
        config["requested_pl_threshold"] = .95
        return config

    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
