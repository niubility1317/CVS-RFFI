"""RIEI LoRa single-seed run with mild Adam weight decay."""
import torch

from . import cis_comparison_train as common
from . import native_iq_drift_raw as runner
from . import native_iq_optimizer_smoke as checks
from . import native_iq_train as train

RUN = "20261205-phase1-lora-riei-adamwd-pl-s2026092702-r07"
METHOD = "riei"
BUDGET = (100, 32, .0001, 1)
WEIGHT_DECAY = .0001


def job_config(runtime, kind):
    config = runner.original.source_job_config(runtime, kind, METHOD)
    config.update(riei_adam_weight_decay=WEIGHT_DECAY, gpu_memory_fraction=.125)
    return config


def optimizers(model, method, lr):
    if method != METHOD:
        raise ValueError("RIEI optimizer belongs only to the RIEI candidate")
    return (torch.optim.Adam(list(model.ec.parameters()) + list(model.rc.parameters()),
                             lr=lr, weight_decay=WEIGHT_DECAY),
            torch.optim.Adam(model.fed.parameters(), lr=lr, weight_decay=WEIGHT_DECAY))


def configure():
    runner.RUN = RUN
    runner.METHOD = METHOD
    runner.BUDGET = BUDGET
    runner.job_config = job_config
    runner.smoke = lambda config: checks.smoke(config, METHOD, 1)
    runner.paper_step = common._step
    train._optimizers = optimizers


if __name__ == "__main__":
    configure()
    runner.main()
