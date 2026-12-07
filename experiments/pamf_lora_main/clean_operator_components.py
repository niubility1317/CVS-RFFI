"""Replace one learned receive-action component on native Clean IQ."""

import torch

from .observation_gain import rms
from .observation_gain_clean_probe import IdentityAction


REPLACEMENTS = ("unit_amplitude", "unit_phase", "identity_fir", "identity_timing", "identity_solve")
MODES = ("raw", "learned", "off", *REPLACEMENTS)
CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "strongest"),
    *((mode, "learned") for mode in REPLACEMENTS),
    *((mode, "strongest") for mode in REPLACEMENTS),
)


def components(action):
    channel = action.channel
    if channel.receive_amplitude is None or channel.response_normalizer is None:
        raise ValueError("Clean component readouts require separate normalized receive amplitude")
    # Hold the calibrated scalar normalization and all other components fixed.
    amplitude = channel._replace(rotation=channel.rotation / channel.receive_amplitude)
    phase = channel._replace(rotation=channel.rotation.abs().to(channel.rotation.dtype))
    fir = channel._replace(fir=IdentityAction())
    return {
        "unit_amplitude": action._replace(channel=amplitude),
        "unit_phase": action._replace(channel=phase),
        "identity_fir": action._replace(channel=fir),
        "identity_timing": channel,
        "identity_solve": IdentityAction(),
    }


def readouts(model, raw, _noiseless, _oracle):
    cfg = model.config
    if (cfg.get("physical_inverse_ridge") != .05 or cfg.get("post_correction_precision")
            or cfg.get("cg_steps") != 12 or cfg.get("second_stage_measurement") != "carried"):
        raise ValueError("Expected the frozen R172 0.05 inverse with carried observations")
    learned = model._restore(raw, capture=True, capture_joint=True)
    off = model._restore(raw, solve_gain_mode="off")
    original = learned.stages[0].equation.action
    choices = components(original)
    scale = rms(raw).flatten()
    operated = original.apply(raw)
    metrics = {
        "learned_action_identity_error": (rms(operated - raw).flatten() / scale).tolist(),
        "learned_receive_amplitude": original.channel.receive_amplitude.flatten().tolist(),
        "learned_response_normalizer": original.channel.response_normalizer.flatten().tolist(),
    }
    waves = [raw, learned.restored, off.restored]
    for name, action in choices.items():
        metrics[f"{name}_action_identity_error"] = (rms(action.apply(raw) - raw).flatten() / scale).tolist()
        output = model._restore(raw, known_solve_action=action, capture=True)
        metrics[f"{name}_output_edit"] = (rms(output.restored - raw).flatten() / scale).tolist()
        for i, stage in enumerate(output.stages, 1):
            _, _, solved = stage.trajectory
            metrics[f"{name}_stage{i}_edit"] = (rms(solved - raw).flatten() / scale).tolist()
        waves.append(output.restored)
    return waves, metrics
