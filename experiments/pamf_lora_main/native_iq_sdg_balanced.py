"""Same-seed SDG with source-diagnosed contrast weighting and learning rate."""
import torch
from torch.nn import functional as F

from . import cis_comparison_train as common
from . import native_iq_models as models
from . import native_iq_run as original
from . import native_iq_sdg_b32 as runner


RUN = "20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03"
BUDGET = (200, 32, .0003, 1)
SUPERVISED_WEIGHT = .1
ADVERSARIAL_WEIGHT = 10.


def job_config(runtime, kind):
    config = original.source_job_config(runtime, kind, "sdg")
    config.update(sdg_supervised_contrast_weight=SUPERVISED_WEIGHT,
                  sdg_adversarial_contrast_weight=ADVERSARIAL_WEIGHT,
                  gpu_memory_fraction=.16)
    return config


def balanced_step(model, method, clean, augmented, satellite, labels, receivers, unlabeled,
                  optimizer, encoder_optimizer, stage, tool):
    if method != "sdg" or stage != 1 or encoder_optimizer is not None:
        raise ValueError("Balanced SDG objective accepts only its own single stage")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    inputs = models.input_for("sdg", torch.cat((clean, augmented)))
    features, logits = model(inputs)
    n = len(labels)
    identity = F.cross_entropy(logits[n:], labels)
    supervised = SUPERVISED_WEIGHT * tool(features.unsqueeze(1), labels.repeat(2), adv=False)
    views = torch.arange(2, device=labels.device).repeat_interleave(n)
    adversarial = ADVERSARIAL_WEIGHT * tool(features.unsqueeze(1), views, adv=True)
    sat = .5 * F.cross_entropy(models.identity(model, "sdg", satellite), labels, label_smoothing=.01)
    pl, accepted = (common._pseudo(model, "sdg", unlabeled) if unlabeled is not None
                    else (identity.new_zeros(()), 0))
    loss = identity + supervised + adversarial + sat + pl
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite balanced SDG objective")
    loss.backward()
    optimizer.step()
    return float(loss.detach()), accepted


def configure():
    # The adjustment is confined to these freshly launched worker processes.
    runner.RUN = RUN
    runner.BUDGET = BUDGET
    runner.job_config = job_config
    common._step = balanced_step


if __name__ == "__main__":
    configure()
    runner.main()
