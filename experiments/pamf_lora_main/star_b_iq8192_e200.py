"""Full 8192-point STAR B: 200-epoch capacity and regularization experiment."""
from dataclasses import replace
from torch import nn

from . import native_iq_full8192_star_b_pl095_lowmem as parent
from . import native_iq_models as models
from . import native_iq_sdg_b32 as runner
from experiments.star_pamf_practical import training as star

RUN = "20261212-phase1-lora-star8192-e200-wd-pl095-s2026092702-r02"
POOL_RUN = "20261212-phase1-lora-star8192-pool128-e200-wd-pl095-s2026092702-r01"


def configure(run_id=RUN, pool_bins=None, *, cpu_offload=True):
    if (run_id, pool_bins) not in ((RUN, None), (POOL_RUN, 128)):
        raise ValueError("Unregistered STAR B experiment configuration")
    parent.configure(cpu_offload=cpu_offload)
    runner.RUN = run_id
    # Preserve the STAR B mechanism and relative 100-epoch teacher/CE/EMA
    # timing while extending the requested training budget to 200 epochs.
    star.RECIPE = replace(
        star.RECIPE, epochs=200, frozen_teacher_epoch=80,
        labeled_ce_ramp_end=110, smooth_lr_end=200, average_from=151,
    )
    original_job_config = runner.job_config

    def job_config(runtime, kind):
        config = original_job_config(runtime, kind)
        config.update(
            star_model_weight_decay=1e-4,
            star_feature_pool_bins=pool_bins,
            star_frozen_teacher_epoch=80,
            star_labeled_ce_ramp_end=110,
        )
        return config

    runner.job_config = job_config
    if pool_bins is not None:
        original_build = models.build

        def pooled_build(method, config):
            model = original_build(method, config)
            if method == "star_b":
                # Pool only the final convolutional feature map. Every original
                # IQ sample still enters the existing STAR IQ/FFT encoder.
                model.encoder.flatten = nn.Sequential(
                    nn.AdaptiveAvgPool1d(pool_bins), nn.Flatten()
                )
            return model

        models.build = pooled_build


if __name__ == "__main__":
    configure()
    runner.main()
