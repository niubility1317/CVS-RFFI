"""Balanced source-U training with the same four intervention classes on both sides."""

import math
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from .observation_gain import rms
from .shared_iq_restorer import power
from .shared_iq_restorer_train import schedule_batch
from .shared_receive_waveform import SharedReceiveWaveform


PAIR_TYPES = ("identity", "fixed_action_two_noises", "two_actions_no_noise", "full_practical")
PRETRAIN = 320
STEPS = 1280
BATCH = 20
LR = .0008
LR_END = .00008
SEED = 2026120541
BATCH_SEED = 2026120543


def training_view(data, alternate, kind, index):
    if kind == "identity":
        return data["clean"], data["clean"], data["clean"]
    if kind == "two_actions_no_noise":
        chosen = data if index == 0 else alternate
        return chosen["signal"], chosen["signal"], data["clean"]
    chosen = alternate if kind == "full_practical" and index else data
    return chosen["observed"][:, index], chosen["signal"], data["clean"]


def relative_mse(estimate, target):
    return (power(estimate - target) / power(target).clamp_min(.01)).mean()


def objective(model, iq, signal, reference, joint):
    scale = rms(iq)
    observed, signal, reference = iq / scale, signal / scale, reference / scale
    state = model.observation(observed, independent=not joint)
    costs = {
        "coarse": relative_mse(state.q, signal),
        "signal": relative_mse(state.signal, signal),
        "direction": (power((state.q - observed) - (signal - observed)) /
                      power(signal - observed).clamp_min(.02)).mean(),
        "action": relative_mse(state.action.apply(reference), signal),
    }
    total = .35 * costs["coarse"] + costs["signal"] + .05 * costs["direction"] + costs["action"]
    if joint:
        first, final = model.stages(observed, state)
        costs.update(first=relative_mse(first.waveform, reference),
                     waveform=relative_mse(final.waveform, reference),
                     joint_signal=relative_mse(final.signal, signal),
                     joint_action=relative_mse(final.action.apply(reference), signal),
                     precision=(state.precision * (state.action.apply(reference) - signal).abs().square()
                                - .05 * state.precision.log()).mean())
        total = (total + .25 * costs["first"] + costs["waveform"] + .6 * costs["joint_signal"]
                 + .5 * costs["joint_action"] + .1 * costs["precision"])
    return total, costs


def fit(arm, seed, data, alternate, microbatch, device="cuda"):
    torch.manual_seed(seed)
    model = SharedReceiveWaveform(arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.0001)
    sampler = np.random.default_rng(BATCH_SEED)
    seen = np.zeros(len(data["clean"]), dtype=bool)
    started = time.monotonic()
    exposures = dict.fromkeys(PAIR_TYPES, 0)
    for step in range(STEPS):
        kind = PAIR_TYPES[step % len(PAIR_TYPES)]
        paired = 1 if kind == "identity" else 2
        rows, _ = schedule_batch(sampler, 5, len(seen) // 5, BATCH)
        seen[rows] = True
        exposures[kind] += paired * len(rows)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = LR_END + .5 * (LR - LR_END) * (1 + math.cos(math.pi * step / (STEPS - 1)))
        totals = {}
        for index in tensor(rows.astype(np.int64, copy=False)).split(microbatch):
            first = {key: value[index] for key, value in data.items()}
            second = {key: value[index] for key, value in alternate.items()}
            for view in range(paired):
                wave = [value.to(device) for value in training_view(first, second, kind, view)]
                loss, costs = objective(model, *wave, joint=step >= PRETRAIN)
                factor = len(index) / (BATCH * paired)
                (loss * factor).backward()
                for name, value in costs.items():
                    totals[name] = totals.get(name, 0.) + factor * value.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in (0, PRETRAIN - 1, PRETRAIN, STEPS - 1) or (step + 1) % 40 == 0:
            print("SOURCE_FIT", arm, step + 1, kind, {name: round(float(value), 6) for name, value in totals.items()},
                  flush=True)
    return model.eval(), {
        "steps": STEPS, "pretrain_steps": PRETRAIN, "joint_steps": STEPS - PRETRAIN,
        "source_physical_packets": int(seen.sum()), "view_exposures": exposures,
        "parameters": sum(value.numel() for value in model.parameters()), "seconds": time.monotonic() - started,
    }
