"""STAR B PL 0.95 with mathematically equivalent segmented activation checkpointing."""
import torch

from . import native_iq_full8192_star_b_pl095 as parent
from . import native_iq_sdg_b32 as runner
from experiments.star_pamf_practical import training as star

RUN = '20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03'

from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from experiments.pamf_lora_main.native_iq_full8192_adapter import preserve_bn_during_recompute
from experiments.star_pamf_practical.view_bn import encode_view as original_encode_view, view_context

def segmented_encode_view(encoder, x, view):
    if not torch.is_grad_enabled() or not encoder.training:
        return original_encode_view(encoder, x, view)
    def group1(z):
        return encoder.maxpool1(encoder.batchnorm1(F.relu(encoder.conv1(z))))
    def group2(z):
        z=encoder.maxpool2(encoder.batchnorm2(F.relu(encoder.conv2(z))))
        return encoder.batchnorm21(F.relu(encoder.conv21(z)))
    def group3(z):
        z=encoder.maxpool3(encoder.batchnorm3(F.relu(encoder.conv3(z))))
        return encoder.batchnorm31(F.relu(encoder.conv31(z)))
    def group4(z):
        z=encoder.maxpool4(encoder.batchnorm4(F.relu(encoder.conv4(z))))
        z=encoder.batchnorm5(F.relu(encoder.conv5(z)))
        return encoder.maxpool6(encoder.batchnorm6(F.relu(encoder.conv6(z))))
    def group5(z):
        z=encoder.maxpool7(encoder.batchnorm7(F.relu(encoder.conv7(z))))
        return encoder.batchnorm71(F.relu(encoder.conv71(z)))
    def group6(z):
        z=encoder.maxpool8(encoder.batchnorm8(F.relu(encoder.conv8(z))))
        z=encoder.maxpool9(encoder.batchnorm9(F.relu(encoder.conv9(z))))
        z=encoder.flatten(z)
        return F.relu(encoder.linear2(F.relu(encoder.linear1(z))))
    for fn in (group1,group2,group3,group4,group5,group6):
        def apply(y, fn=fn):
            with view_context(encoder, view):
                return fn(y)
        x=checkpoint(apply,x,use_reentrant=False,preserve_rng_state=True,
                     context_fn=lambda:(nullcontext(),preserve_bn_during_recompute(encoder)))
    return x


def configure(*, cpu_offload=True):
    parent.configure()
    runner.RUN = RUN
    star.encode_view = segmented_encode_view
    if cpu_offload:
        original_objective = star.objective

        def objective(*args, **kwargs):
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return original_objective(*args, **kwargs)

        star.objective = objective
    original_config = runner.job_config

    def job_config(runtime, kind):
        config = original_config(runtime, kind)
        config['star_segmented_checkpoint'] = True
        config['star_saved_tensor_cpu_offload'] = cpu_offload
        return config

    runner.job_config = job_config


if __name__ == '__main__':
    configure()
    runner.main()
