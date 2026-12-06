"""Source-U-only shared pretraining and matched one-way restoration branches."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from .observation_gain import rms
from .shared_iq_restorer import power
from .shared_iq_restorer_train import schedule_batch
from .shared_receive_waveform import SharedReceiveWaveform, render_gain
from .shared_receive_waveform_train import (
    BATCH, BATCH_SEED, LR, LR_END, PAIR_TYPES, PRETRAIN, SEED, STEPS,
    objective, relative_mse, training_view,
)


GROUPS = ("front", "frozen", "joint", "legacy", "spectral")
SNAPSHOTS = (0, 80, 160, 320, 640, 960, 1280)
READOUTS = ("raw", "q", "signal", "p1", "x1", "p2", "x2")
FRONT_MODULES = {"direction", "context", "gain"}
PRECISION = {"pretrain": "unit", "front": "unit", "frozen": "unit",
             "joint": "unit", "legacy": "time", "spectral": "frequency"}
FIT_COLUMNS = ("clean", "signal", "observed")


def precision_loss(error, precision, coordinate):
    """The solver treats precision as diagonal in the orthonormal Fourier basis."""
    if coordinate == "frequency":
        error = torch.fft.fft(error, norm="ortho")
    elif coordinate not in ("time", "unit"):
        raise ValueError(f"Unknown precision coordinate: {coordinate}")
    return (precision * error.abs().square() - .05 * precision.log()).mean()


def with_precision(state, group):
    return state._replace(precision=torch.ones_like(state.precision)) if PRECISION[group] == "unit" else state


def select_trainable(model, group):
    if group not in GROUPS:
        raise ValueError(f"Unknown training branch: {group}")
    for name, module in model.named_children():
        enabled = name in FRONT_MODULES if group == "front" else group != "frozen" or name not in FRONT_MODULES
        module.requires_grad_(enabled)


def branch_objective(model, iq, signal, reference, group):
    scale = rms(iq)
    observed, signal, reference = iq / scale, signal / scale, reference / scale
    if group == "front":
        q, basis, gain = model.decompose(observed)
        estimate = render_gain(q, basis, gain)
    else:
        state = with_precision(model.observation(observed), group)
        q, estimate = state.q, state.signal
    costs = {
        "coarse": relative_mse(q, signal),
        "signal": relative_mse(estimate, signal),
        "direction": (power((q - observed) - (signal - observed)) /
                      power(signal - observed).clamp_min(.02)).mean(),
    }
    total = .35 * costs["coarse"] + costs["signal"] + .05 * costs["direction"]
    if group == "front":
        return total, costs

    first, final = model.stages(observed, state)
    predicted_signal = state.action.apply(reference)
    costs.update(action=relative_mse(predicted_signal, signal),
                 first=relative_mse(first.waveform, reference),
                 waveform=relative_mse(final.waveform, reference),
                 joint_signal=relative_mse(final.signal, signal),
                 joint_action=relative_mse(final.action.apply(reference), signal),
                 precision=precision_loss(predicted_signal - signal, state.precision, PRECISION[group]))
    total = (total + costs["action"] + .25 * costs["first"] + costs["waveform"]
             + .6 * costs["joint_signal"] + .5 * costs["joint_action"] + .1 * costs["precision"])
    return total, costs


def forward_readouts(model, iq, group):
    """Return each fixed readout in the input IQ scale, including diagnostic stages in B0."""
    scale = rms(iq)
    observed = iq / scale
    state = with_precision(model.observation(observed), group)
    first, final = model.stages(observed, state)
    values = (iq, *(z * scale for z in (state.q, state.signal, first.prior, first.waveform,
                                         final.prior, final.waveform)))
    return dict(zip(READOUTS, values, strict=True))


def _save(path, value):
    with path.open("xb") as stream:
        torch.save(value, stream)


def _weights(output, step):
    return Path(output) / f"step-{step:04d}.pt"


def _optimizer_state(output):
    return Path(output) / f"training-state-{PRETRAIN:04d}.pt"


def _log(stream, group, step, state, metrics):
    by_view = {}
    for view, record in metrics.items():
        updates, exposures, totals = record
        by_view[view] = {"updates": updates, "view_exposures": exposures,
                         "mean_losses": {key: float(value) / updates for key, value in totals.items()}}
    payload = {"group": group, "step": step, "state": state, "loss_by_view": by_view}
    print(json.dumps(payload, allow_nan=False), file=stream, flush=True)
    print(f"SOURCE_BRANCH {group} {step} {state}", flush=True)
    return by_view


def _run_segment(model, optimizer, sampler, data, alternate, microbatch, output, start, stop, group, seen, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if microbatch <= 0 or len(seen) % 5 or len(seen) < BATCH:
        raise ValueError("Training requires balanced source rows and a positive microbatch")
    count = len(seen) // 5
    metrics = {view: [0, 0, {}] for view in PAIR_TYPES}
    started = time.monotonic()
    snapshots = set(SNAPSHOTS)
    segment = group == "pretrain"
    with (output / "losses.jsonl").open("x", encoding="utf-8") as log:
        if segment:
            _save(_weights(output, 0), model.state_dict())
            _log(log, group, 0, "FROZEN_SNAPSHOT", metrics)
        for step in range(start, stop):
            kind = PAIR_TYPES[step % len(PAIR_TYPES)]
            paired = 1 if kind == "identity" else 2
            rows, _ = schedule_batch(sampler, 5, count, BATCH)
            seen[rows] = True
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = LR_END + .5 * (LR - LR_END) * (1 + math.cos(math.pi * step / (STEPS - 1)))
            totals = {}
            for index in tensor(rows.astype(np.int64, copy=False)).split(microbatch):
                first = {key: data[key][index] for key in FIT_COLUMNS}
                second = {key: alternate[key][index] for key in FIT_COLUMNS}
                for view in range(paired):
                    wave = [value.to(device) for value in training_view(first, second, kind, view)]
                    if segment:
                        loss, costs = objective(model, *wave, joint=False)
                    else:
                        loss, costs = branch_objective(model, *wave, group)
                    factor = len(index) / (BATCH * paired)
                    (loss * factor).backward()
                    for name, value in {"total": loss, **costs}.items():
                        totals[name] = totals.get(name, 0.) + factor * value.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            record = metrics[kind]
            record[0] += 1
            record[1] += BATCH * paired
            for name, value in totals.items():
                record[2][name] = record[2].get(name, 0.) + value
            done = step + 1
            if done in snapshots:
                _save(_weights(output, done), model.state_dict())
            if done in snapshots or done % 40 == 0 or done == start + 1:
                state = "FROZEN_SNAPSHOT" if done in snapshots else "TRAINING"
                by_view = _log(log, group, done, state, metrics)
    return {
        "group": group, "steps_from": start, "steps": stop, "updates": stop - start,
        "model_seed": SEED, "batch_seed": BATCH_SEED, "source_physical_packets": int(seen.sum()),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "precision_coordinate": PRECISION[group], "loss_by_view": by_view, "seconds": time.monotonic() - started,
    }


def pretrain(data, alternate, microbatch, output, *, device="cuda"):
    """Run the historical independent front/backend objectives once on each side."""
    device = torch.device(device)
    torch.manual_seed(SEED)
    model = SharedReceiveWaveform("one_way").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.0001)
    sampler = np.random.default_rng(BATCH_SEED)
    seen = np.zeros(len(data["clean"]), dtype=bool)
    proof = _run_segment(model, optimizer, sampler, data, alternate, microbatch, output, 0, PRETRAIN,
                         "pretrain", seen, device)
    _save(_optimizer_state(output), {
        "step": PRETRAIN, "optimizer": optimizer.state_dict(), "sampler": json.dumps(sampler.bit_generator.state),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "seen": tensor(seen),
    })
    return proof


def fork(group, data, alternate, microbatch, pretrain_root, output, *, device="cuda", model_factory=None):
    """Continue every branch from the same checkpoint, AdamW and batch generator."""
    device = torch.device(device)
    origin = torch.load(_optimizer_state(pretrain_root), map_location="cpu", weights_only=True)
    if origin["step"] != PRETRAIN or origin["seen"].numel() != len(data["clean"]):
        raise ValueError("Expected the common pretrain state for this source panel")
    model = (SharedReceiveWaveform("one_way") if model_factory is None else model_factory()).to(device)
    model.load_state_dict(torch.load(_weights(pretrain_root, PRETRAIN), map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.0001)
    optimizer.load_state_dict(origin["optimizer"])
    select_trainable(model, group)
    sampler = np.random.default_rng()
    sampler.bit_generator.state = json.loads(origin["sampler"])
    torch.set_rng_state(origin["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(origin["cuda_rng"], device)
    seen = np.asarray(origin["seen"].tolist(), dtype=bool)
    return _run_segment(model, optimizer, sampler, data, alternate, microbatch, output,
                        PRETRAIN, STEPS, group, seen, device)
