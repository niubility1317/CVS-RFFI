"""LoRa star_b full-8192 input with its selected source recipe."""
from . import native_iq_star_warm as parent
from . import native_iq_sdg_b32 as runner
from . import native_iq_full8192_adapter as adapter

RUN = "20261206-phase1-lora-star-b-full8192-pl-s2026092702-r01"


def configure():
    parent.configure()
    original_job_config = runner.job_config

    def full_job_config(runtime, kind):
        config = original_job_config(runtime, kind)
        config.update(input_samples=8192, gpu_memory_fraction=.45)
        if config["method"] == "star_b":
            config["star_encoding_samples"] = 65536
            config["star_activation_checkpoint"] = True
        return config

    runner.RUN = RUN
    runner.job_config = full_job_config
    adapter.activate()


if __name__ == "__main__":
    configure()
    runner.main()
