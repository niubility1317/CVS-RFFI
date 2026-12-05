"""Original method backbones for the native LoRa I/Q representations."""
import importlib
import sys

from .native_iq_inputs import METHODS


def build(method, config):
    if method == "riei":
        from baselines.riei_fd.model import RIEIModel
        return RIEIModel(10, 5, fed_variant="short_stem1d")
    if method == "drift":
        from baselines.drift.model import DRIFTModel
        return DRIFTModel(10, 5, domain_discriminator_layers=2, dropout=0.2)
    if method == "ibrff":
        sys.path.insert(0, config["ibrff_model_root"])
        from backbones.FAN import FAN
        return FAN(seq_len=256, in_chans=2, patch_size=32, embed_dim=128,
                   mlp_ratio=2., dr=.1, num_classes=10, bottleneck_type="DSCNN",
                   use_SAF=True, use_FAF=True)
    if method == "sdg":
        sys.path.insert(0, config["sdg_model_root"])
        return importlib.import_module("util.CNNmodel").MACNN(in_channels=2, channels=8, num_classes=10)
    if method == "star_b":
        from experiments.star_pamf_practical.training import new_model
        return new_model("cpu", classes=10)
    raise ValueError(f"Unknown native LoRa method: {method}")


def input_for(method, iq):
    expected = 8192 if method == "sdg" else 256
    if method not in METHODS or iq.ndim != 3 or tuple(iq.shape[1:]) != (2, expected):
        raise ValueError(f"Unexpected I/Q dimensions for {method}")
    return iq


def identity(model, method, iq):
    x = input_for(method, iq)
    if method == "star_b":
        from experiments.star_pamf_practical.training import forward
        return forward(model, x, stochastic=False)[1]
    if method == "riei":
        return model.ec(model.fed(x)[:, :model.emitter_feature_dim])
    if method == "drift":
        return model.tx_classifier(model.encoder(x)[:, :model.split_dim])
    if method in ("sdg", "ibrff"):
        return model(x)[1]
    raise ValueError(f"Unknown native LoRa method: {method}")
