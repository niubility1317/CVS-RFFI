"""Full-packet I/Q adapters for the existing LoRa comparison methods."""
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from . import native_iq_models as models
from . import native_iq_train as train
from .physical import rms_normalize
from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.view_bn import ViewBatchNorm, encode_view as original_encode_view
from torch.utils.checkpoint import checkpoint

METHODS = ("riei", "drift", "ibrff", "star_b")
_original_build = models.build


def iq_tensor(packets, method, device):
    if method not in METHODS:
        raise ValueError("Full-packet adapter supports the four registered methods")
    packets = np.asarray(packets)
    if packets.ndim == 2 and packets.shape[1] == 8192 and np.iscomplexobj(packets):
        iq = np.stack((packets.real, packets.imag), axis=1)
    elif packets.ndim == 3 and packets.shape[1:] == (2, 8192):
        iq = packets
    else:
        raise ValueError("Expected full complex packets or [B, 2, 8192] IQ")
    iq = np.ascontiguousarray(iq, dtype=np.float32)
    if not np.isfinite(iq).all() or np.any(np.mean(np.sum(iq * iq, axis=1), axis=1) <= 0):
        raise ValueError("LoRa input must have finite nonzero energy")
    return rms_normalize(torch.frombuffer(iq, dtype=torch.float32).reshape(iq.shape).to(device))


def input_for(method, iq):
    if method not in METHODS or iq.ndim != 3 or tuple(iq.shape[1:]) != (2, 8192):
        raise ValueError("Full-packet method expects [B, 2, 8192] IQ")
    return iq


def build(method, config):
    if method != "ibrff":
        model = _original_build(method, config)
        if method == "riei":
            original_forward = model.fed.forward
            model.fed.forward = lambda x: checkpointed_encoder_forward(model.fed, original_forward, x)
        return model
    import sys
    sys.path.insert(0, config["ibrff_model_root"])
    from backbones.FAN import FAN
    return FAN(seq_len=8192, in_chans=2, patch_size=32, embed_dim=128,
               mlp_ratio=2., dr=.1, num_classes=10, bottleneck_type="DSCNN",
               use_SAF=True, use_FAF=True)


def star_encode_iq(x):
    if x.ndim != 3 or tuple(x.shape[1:]) != (2, 8192):
        raise ValueError("STAR full-packet encoding expects [B, 2, 8192] IQ")
    iq = torch.complex(x[:, 0], x[:, 1])
    padded = F.pad(iq, (0, 8192))
    spectrum = torch.fft.fft(padded, dim=-1, norm="ortho")
    missing = torch.zeros_like(padded)
    encoded = torch.cat((padded, missing, spectrum, missing), dim=-1)
    return torch.stack((encoded.real, encoded.imag), dim=1)


@contextmanager
def preserve_bn_during_recompute(encoder):
    snapshots = []
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            names = ["running_mean", "running_var", "num_batches_tracked"]
            if isinstance(layer, ViewBatchNorm):
                names += ["sg_running_mean", "sg_running_var", "sg_num_batches_tracked"]
            for name in names:
                buffer = getattr(layer, name, None)
                if buffer is not None:
                    snapshots.append((buffer, buffer.clone()))
    try:
        yield
    finally:
        with torch.no_grad():
            for buffer, previous in snapshots:
                buffer.copy_(previous)


def checkpointed_encoder_forward(encoder, forward, x):
    if not torch.is_grad_enabled() or not encoder.training:
        return forward(x)
    return checkpoint(
        forward, x, use_reentrant=False, preserve_rng_state=True,
        context_fn=lambda: (nullcontext(), preserve_bn_during_recompute(encoder)),
    )


def checkpointed_star_encode_view(encoder, x, view):
    if not torch.is_grad_enabled() or not encoder.training:
        return original_encode_view(encoder, x, view)
    return checkpoint(
        lambda value: original_encode_view(encoder, value, view), x,
        use_reentrant=False, preserve_rng_state=True,
        context_fn=lambda: (nullcontext(), preserve_bn_during_recompute(encoder)),
    )


def activate():
    train.iq_tensor = iq_tensor
    models.input_for = input_for
    models.build = build
    star.encode_iq = star_encode_iq
    star.encode_view = checkpointed_star_encode_view
