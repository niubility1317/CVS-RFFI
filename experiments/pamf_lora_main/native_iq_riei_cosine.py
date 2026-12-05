"""RIEI LoRa same-seed source optimization with cosine LR."""
from . import native_iq_drift_raw as runner
from . import native_iq_riei_adamwd as baseline

RUN = "20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11"
BUDGET = (200, 32, .0001, 1)


def job_config(runtime, kind):
    config = baseline.job_config(runtime, kind)
    config.update(riei_cosine_schedule=True, riei_lr_floor_ratio=.1)
    return config


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.BUDGET = BUDGET
    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
