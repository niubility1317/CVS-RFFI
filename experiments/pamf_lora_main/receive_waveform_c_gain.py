"""Matched LoRa dose calibration on a frozen source-only B0 direction."""

import copy
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import tensor

from .observation_gain import rms, zero_head
from .shared_iq_restorer import power
from .shared_iq_restorer_train import schedule_batch
from .shared_receive_waveform import BANDS, SharedReceiveWaveform, band_mean, repeat_context
from .shared_receive_waveform_train import BATCH, BATCH_SEED, LR, LR_END, PAIR_TYPES, PRETRAIN, SEED, STEPS, training_view


MODES = ("bounded", "withdraw")
MIN_DOSE = {"bounded": .5, "withdraw": 0.}
MAX_DOSE = 1.75
CLEAN_PENALTY = 3.
CACHE_MICROBATCH = 8
FIT_COLUMNS = ("clean", "signal", "observed")


def apply_dose(iq, direction, dose, scale):
    spectrum = (direction.unflatten(-1, (BANDS, -1)) * dose[..., None]).flatten(-2)
    return iq + scale * torch.fft.ifft(spectrum, norm="ortho")


class WithdrawableGain(nn.Module):
    """Preserve the old direction and choose the real dose from current IQ only."""

    def __init__(self, mode, base=None):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown dose mode: {mode}")
        self.mode = mode
        self.base = SharedReceiveWaveform("one_way") if base is None else copy.deepcopy(base)
        self.base.eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Conv1d(7, 12, 3, padding=1, padding_mode="circular"),
                                  nn.SiLU(), zero_head(nn.Conv1d(12, 1, 1)))

    @torch.no_grad()
    def direction_and_features(self, iq):
        scale = rms(iq)
        observed = iq / scale
        coarse, old_direction, old_gain = self.base.decompose(observed)
        direction = -old_direction
        repeat, coherence, count = repeat_context(observed)
        repeat_spectrum = torch.fft.fft(repeat, norm="ortho")
        edit_power = band_mean(direction.abs().square())
        repeat_power = band_mean(repeat_spectrum.abs().square())
        agreement = band_mean((direction.conj() * repeat_spectrum).real)
        agreement = agreement / (edit_power * repeat_power).clamp_min(1e-12).sqrt()
        features = torch.stack((
            band_mean(torch.fft.fft(observed, norm="ortho").abs().square()).log1p(),
            (8 * edit_power).log1p(), (8 * repeat_power).log1p(), agreement.clamp(-1., 1.),
            coherence.expand(-1, BANDS), count.expand(-1, BANDS), 1. - old_gain,
        ), dim=1)
        return direction, features, scale, coarse * scale

    def dose(self, features):
        return (1. + self.head(features).squeeze(1)).clamp(MIN_DOSE[self.mode], MAX_DOSE)

    def readout(self, iq):
        direction, features, scale, coarse = self.direction_and_features(iq)
        dose = self.dose(features)
        return apply_dose(iq, direction, dose, scale), dose, coarse

    def forward(self, iq):
        return self.readout(iq)[0]


class QuadraticBatch(NamedTuple):
    features: torch.Tensor
    edit_power: torch.Tensor
    target_power: torch.Tensor
    alignment: torch.Tensor
    reference_power: torch.Tensor


@torch.no_grad()
def compress_pair(model, iq, signal):
    direction, features, scale, _ = model.direction_and_features(iq)
    target = torch.fft.fft((signal - iq) / scale, norm="ortho")
    return QuadraticBatch(features, band_mean(direction.abs().square()), band_mean(target.abs().square()),
                          band_mean((direction.conj() * target).real), power(signal / scale).clamp_min(.01))


def compressed_objective(dose, cached, *, clean):
    """Evaluate the exact Parseval quadratic without re-running the frozen LoRa U-Net."""
    edit = dose.square() * cached.edit_power
    error = (cached.target_power - 2. * dose * cached.alignment + edit).clamp_min(0.)
    waveform = (error.mean(-1, keepdim=True) / cached.reference_power).mean()
    preservation = edit.mean() if clean else waveform.new_zeros(())
    return waveform + CLEAN_PENALTY * preservation, waveform, preservation


@torch.no_grad()
def build_cache(model, data, alternate, device):
    n = len(data["clean"])
    cached = {}
    for kind in PAIR_TYPES:
        count = 1 if kind == "identity" else 2
        for view in range(count):
            if kind == "full_practical" and view == 0:
                cached[kind, view] = cached["fixed_action_two_noises", 0]
                continue
            batches = []
            for start in range(0, n, CACHE_MICROBATCH):
                block = slice(start, start + CACHE_MICROBATCH)
                first = {key: data[key][block] for key in FIT_COLUMNS}
                second = {key: alternate[key][block] for key in FIT_COLUMNS}
                y, signal, _ = training_view(first, second, kind, view)
                batches.append(QuadraticBatch(*(part.cpu() for part in compress_pair(model, y.to(device), signal.to(device)))))
            cache = QuadraticBatch(*(torch.cat(fields) for fields in zip(*batches, strict=True)))
            if not all(torch.isfinite(field).all() for field in cache):
                raise FloatingPointError("Nonfinite cached waveform dose calibration statistics")
            cached[kind, view] = cache
            print(f"SOURCE_C_GAIN_CACHE {model.mode} {kind} {view} packets={n}", flush=True)
    return cached


def fit(mode, base, data, alternate, output, *, device="cuda"):
    """Train dose only, retaining the matched original four-view sequence and schedule."""
    if len(data["clean"]) % 5 or len(data["clean"]) < BATCH:
        raise ValueError("Dose calibration requires balanced source rows from five receivers")
    device = torch.device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = WithdrawableGain(mode, base).to(device)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=LR, weight_decay=.0001)
    n = len(data["clean"])
    sampler = np.random.default_rng(BATCH_SEED)
    # Continue the same source sampling position as the 960-update B branches.
    for _ in range(PRETRAIN):
        schedule_batch(sampler, 5, n // 5, BATCH)
    seen = np.zeros(n, dtype=bool)
    started = time.monotonic()
    updates = dict.fromkeys(PAIR_TYPES, 0)
    exposures = dict.fromkeys(PAIR_TYPES, 0)
    totals = {kind: torch.zeros(3, device=device) for kind in PAIR_TYPES}
    with (output / "losses.jsonl").open("x", encoding="utf-8") as log:
        cache = build_cache(model, data, alternate, device)
        cache_seconds = time.monotonic() - started
        for step in range(PRETRAIN, STEPS):
            kind = PAIR_TYPES[step % len(PAIR_TYPES)]
            count = 1 if kind == "identity" else 2
            rows, _ = schedule_batch(sampler, 5, n // 5, BATCH)
            seen[rows] = True
            idx = tensor(rows.astype(np.int64, copy=False))
            optimizer.param_groups[0]["lr"] = LR_END + .5 * (LR - LR_END) * (1 + math.cos(math.pi * step / (STEPS - 1)))
            optimizer.zero_grad(set_to_none=True)
            for view in range(count):
                cached = QuadraticBatch(*(field.index_select(0, idx).to(device) for field in cache[kind, view]))
                dose = model.dose(cached.features)
                losses = compressed_objective(dose, cached, clean=kind == "identity")
                (losses[0] / count).backward()
                totals[kind] += torch.stack(tuple(loss.detach() for loss in losses)) / count
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates[kind] += 1
            exposures[kind] += BATCH * count
            done = step + 1
            if done == PRETRAIN + 1 or done % 80 == 0 or done == STEPS:
                by_view = {}
                for name in PAIR_TYPES:
                    means = (totals[name] / updates[name]).tolist() if updates[name] else ()
                    by_view[name] = {"updates": updates[name], "view_exposures": exposures[name],
                                     "mean_losses": dict(zip(("total", "waveform", "clean"), means))}
                print(json.dumps({"mode": mode, "step": done, "loss_by_view": by_view}, allow_nan=False),
                      file=log, flush=True)
                print(f"SOURCE_C_GAIN {mode} {done} updates={sum(updates.values())}", flush=True)
    with (output / "model.pt").open("xb") as stream:
        torch.save(model.state_dict(), stream)
    return {
        "steps": STEPS - PRETRAIN, "steps_from": PRETRAIN, "steps_to": STEPS,
        "updates": STEPS - PRETRAIN, "model_seed": SEED, "batch_seed": BATCH_SEED,
        "source_physical_packets": int(seen.sum()), "view_exposures": exposures,
        "loss_by_view": by_view, "cache_seconds": cache_seconds,
        "seconds": time.monotonic() - started, "minimum_dose": MIN_DOSE[mode], "maximum_dose": MAX_DOSE,
        "clean_penalty": CLEAN_PENALTY, "trainable_parameters": sum(p.numel() for p in model.head.parameters()),
    }
