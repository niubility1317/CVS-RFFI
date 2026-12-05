"""STAR B LoRa same-seed run with mild model optimizer weight decay."""
from . import native_iq_sdg_b32 as runner
from . import native_iq_star_warm as baseline

RUN = "20261206-phase1-lora-star-b-adamwd-pl-s2026092702-r10"
MODEL_WEIGHT_DECAY = .0001


def job_config(runtime, kind):
    config = baseline.job_config(runtime, kind)
    config["star_model_weight_decay"] = MODEL_WEIGHT_DECAY
    return config


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
