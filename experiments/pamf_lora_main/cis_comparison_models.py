"""Original comparison backbones with a common LoRa 52 x 126 CIS input.

The one-dimensional models receive the same 6552 real spectral values,
reshaped into two contiguous 26 x 126 channels. No IQ is reconstructed.
"""
import importlib
import sys

import torch
from torch.nn import functional as F


METHODS = ('resnet18', 'riei', 'drift', 'ibrff', 'sdg', 'star_b')


def channels(spec):
    if spec.ndim != 4 or tuple(spec.shape[1:]) != (1, 52, 126):
        raise ValueError('Every method requires a [B,1,52,126] CIS spectrogram')
    return spec.reshape(len(spec), 2, 26 * 126)


def build(method, config):
    if method == 'resnet18':
        from .comparison import lora_resnet
        return lora_resnet()
    if method == 'riei':
        from baselines.riei_fd.model import RIEIModel
        return RIEIModel(10, 5, fed_variant='short_stem1d')
    if method == 'drift':
        from baselines.drift.model import DRIFTModel
        return DRIFTModel(10, 5, domain_discriminator_layers=2)
    if method == 'ibrff':
        sys.path.insert(0, config['ibrff_model_root'])
        from backbones.FAN import FAN
        return FAN(seq_len=3296, in_chans=2, patch_size=32, embed_dim=128,
                   mlp_ratio=2., dr=.1, num_classes=10, bottleneck_type='DSCNN',
                   use_SAF=True, use_FAF=True)
    if method == 'sdg':
        sys.path.insert(0, config['sdg_model_root'])
        author = importlib.import_module('util.CNNmodel')
        return author.MACNN(in_channels=2, channels=8, num_classes=10)
    if method == 'star_b':
        from experiments.star_pamf_practical import training
        training.encode_iq = channels
        return training.new_model('cpu', classes=10)
    raise ValueError(f'Unknown CIS comparison method {method}')


def input_for(method, spec):
    x = channels(spec)
    # FAN requires an integer number of 32-point patches. The final 20
    # positions are zero padding; all 6552 input values are retained.
    return F.pad(x, (0, 20)) if method == 'ibrff' else x


def identity(model, method, spec):
    if method == 'star_b':
        from experiments.star_pamf_practical.training import forward
        return forward(model, spec, stochastic=False)[1]
    x = input_for(method, spec)
    if method == 'riei':
        return model.ec(model.fed(x)[:, :model.emitter_feature_dim])
    if method == 'drift':
        return model.tx_classifier(model.encoder(x)[:, :model.split_dim])
    if method in ('sdg', 'ibrff'):
        return model(x)[1]
    if method == 'resnet18':
        return model(x)
    raise ValueError(f'Unknown CIS comparison method {method}')
