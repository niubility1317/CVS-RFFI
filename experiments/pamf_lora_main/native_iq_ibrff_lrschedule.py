"""IB-RFF LoRa single-seed run with a slower source-loss LR schedule."""
from . import cis_comparison_train as common
from . import native_iq_drift_raw as runner
from . import native_iq_optimizer_smoke as checks

RUN = "20261205-phase1-lora-ibrff-lrschedule-pl-s2026092702-r08"
METHOD = "ibrff"
BUDGET = (200, 32, .001, 2)


def job_config(runtime, kind):
    config = runner.original.source_job_config(runtime, kind, METHOD)
    config.update(ibrff_lr_factor=.5, ibrff_lr_patience=10, ibrff_lr_min=1e-5,
                  gpu_memory_fraction=.125)
    return config


def configure():
    runner.RUN = RUN
    runner.METHOD = METHOD
    runner.BUDGET = BUDGET
    runner.job_config = job_config
    runner.smoke = lambda config: checks.smoke(config, METHOD, 2)
    runner.paper_step = common._step


if __name__ == "__main__":
    configure()
    runner.main()
