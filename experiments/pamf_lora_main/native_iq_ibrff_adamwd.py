"""IB-RFF LoRa same-seed run with mild Adam weight decay."""
import torch

from . import native_iq_drift_raw as runner
from . import native_iq_ibrff_lrschedule as baseline
from . import native_iq_train as train

RUN = "20261206-phase1-lora-ibrff-adamwd-pl-s2026092702-r13"
WEIGHT_DECAY = .0001


def job_config(runtime, kind):
    config = baseline.job_config(runtime, kind)
    config["ibrff_model_weight_decay"] = WEIGHT_DECAY
    return config


def optimizers(model, method, lr):
    if method != "ibrff":
        raise ValueError("IB-RFF optimizer belongs only to the IB-RFF candidate")
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY), None


def configure():
    baseline.configure()
    runner.RUN = RUN
    runner.job_config = job_config
    train._optimizers = optimizers


if __name__ == "__main__":
    configure()
    runner.main()
