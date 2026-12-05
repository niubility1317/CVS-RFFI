"""RIEI LoRa source generalization with moderate Adam weight decay."""
import torch

from . import native_iq_drift_raw as runner
from . import native_iq_riei_adamwd as baseline
from . import native_iq_train as train

RUN = "20261206-phase1-lora-riei-adamwd5e4-pl-s2026092702-r15"
WEIGHT_DECAY = .0005


def job_config(runtime, kind):
    config = baseline.job_config(runtime, kind)
    config["riei_adam_weight_decay"] = WEIGHT_DECAY
    return config


def optimizers(model, method, lr):
    if method != "riei":
        raise ValueError("RIEI optimizer belongs only to the RIEI candidate")
    return (torch.optim.Adam(list(model.ec.parameters()) + list(model.rc.parameters()),
                             lr=lr, weight_decay=WEIGHT_DECAY),
            torch.optim.Adam(model.fed.parameters(), lr=lr, weight_decay=WEIGHT_DECAY))


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.job_config = job_config
    train._optimizers = optimizers


if __name__ == "__main__":
    configure()
    runner.main()
