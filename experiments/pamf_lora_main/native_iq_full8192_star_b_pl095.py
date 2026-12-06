"""STAR B full-packet LoRa with dual-confidence PL threshold 0.95."""
from dataclasses import replace

from . import native_iq_full8192_star_b as parent
from . import native_iq_sdg_b32 as runner
from experiments.star_pamf_practical import training as star

RUN = "20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r02"


def configure():
    parent.configure()
    runner.RUN = RUN
    star.RECIPE = replace(star.RECIPE, pseudo_threshold=.95)
    original = runner.job_config

    def job_config(runtime, kind):
        config = original(runtime, kind)
        config["star_pseudo_threshold"] = .95
        return config

    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
