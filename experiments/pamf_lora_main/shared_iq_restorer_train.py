"""Matched, source-IQ-only fitting for SharedIQRestorer."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main.shared_iq_restorer import SharedIQRestorer, power


def partition(ids, receivers, per_receiver, seed):
    if ids.ndim != 1 or ids.shape != receivers.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique physical source rows with receiver metadata")
    rng = np.random.default_rng(seed)
    selected = [rng.choice(ids[receivers == rx], per_receiver, replace=False)
                for rx in np.unique(receivers)]
    positions = np.arange(per_receiver)
    primary = positions % 6
    low = np.where(positions // 6 % 2 == 0, 2, 5)
    low = np.where(primary == low, 7 - low, low)
    return np.stack(selected), np.tile(np.stack((primary, low)), (1, len(selected)))


def schedule_batch(rng, groups, count, batch):
    if batch % groups:
        raise ValueError("Effective batch must allocate equally to source receivers")
    rows = np.concatenate([rx * count + rng.choice(count, batch // groups, replace=False)
                           for rx in range(groups)])
    return rng.permutation(rows), rng.integers(0, 2, size=batch)


def phase_align(reference, value):
    cross = (value * reference.conj()).mean(-1, keepdim=True)
    unit = torch.where(cross.abs() > 1e-8, cross / cross.abs().clamp_min(1e-8), 1.)
    return reference * unit.detach()


def fit_error(value, reference):
    return (power(value - phase_align(reference, value)) / power(reference).clamp_min(1e-8)).mean()


def objective(model, clean, disturbed, weights):
    result = model.restore(torch.cat((disturbed, clean)))
    n = len(clean)
    restored, preserved = result.restored.split(n)
    fft_output = torch.fft.fft(restored, norm="ortho").abs().log1p()
    fft_clean = torch.fft.fft(clean, norm="ortho").abs().log1p()
    ideal = phase_align(clean, disturbed) / result.scale[:n]
    if result.action is not None:
        # The same observed-action loss is evaluated for each arm. The residual arm uses A=I.
        ideal = result.action.apply(torch.cat((ideal, clean / result.scale[n:])))[:n]
    terms = dict(
        reconstruction=fit_error(restored, clean),
        spectrum=F.smooth_l1_loss(fft_output, fft_clean),
        coarse=fit_error(result.coarse[:n], clean),
        stage_one=fit_error(result.stages[0].restored[:n], clean),
        clean_identity=(power(preserved - clean) / power(clean).clamp_min(1e-8)).mean(),
        observation=power(result.received[:n] - ideal).mean(),
    )
    return sum(weights[name] * value for name, value in terms.items()), terms


def fit(arm, recipe, clean, disturbed, groups, microbatch, seed):
    cfg = recipe["optimizer"]
    batch = cfg["effective_batch"]
    if cfg["name"] != "AdamW" or cfg["freeze"] != "last_update" or batch % microbatch:
        raise ValueError("Expected last-update AdamW with exact gradient accumulation")
    if disturbed.shape != (2, *clean.shape):
        raise ValueError("Expected exactly two native disturbed views per physical row")
    torch.manual_seed(seed)
    model = SharedIQRestorer(recipe["model"], arm).to(clean.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["steps"], eta_min=cfg["min_learning_rate"])
    rng = np.random.default_rng(recipe["sampling"]["batch_seed"])
    n = len(clean)
    exposure = np.zeros((2, n), dtype=np.int32)
    gradient_norms = {}
    log = []
    start = time.monotonic()
    for step in range(cfg["steps"]):
        positions, views = schedule_batch(rng, groups, n // groups, batch)
        np.add.at(exposure, (views, positions), 1)
        rows = tensor(positions.astype(np.int64, copy=False), clean.device)
        inputs = disturbed[tensor(views.astype(np.int64, copy=False), clean.device), rows]
        samples = clean[rows]
        optimizer.zero_grad(set_to_none=True)
        snapshot = step == 0 or (step + 1) % 40 == 0 or step + 1 == cfg["steps"]
        monitors = []
        for x, y in zip(samples.split(microbatch), inputs.split(microbatch), strict=True):
            loss, terms = objective(model, x, y, recipe["loss"])
            (loss * microbatch / batch).backward()
            if snapshot:
                monitors.append(torch.stack([loss.detach(), *(v.detach() for v in terms.values())]))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
        if snapshot:
            if not bool(norm.isfinite()):
                raise FloatingPointError(f"Nonfinite {arm} gradient at step {step + 1}")
            if step == 0:
                for name, module in model.named_children():
                    gradients = [p.grad for p in module.parameters()]
                    if any(g is None for g in gradients):
                        raise ValueError(f"Disconnected active module: {arm}/{name}")
                    magnitude = float(sum(g.square().sum() for g in gradients).sqrt())
                    if magnitude <= 0:
                        raise ValueError(f"Zero gradient in active module: {arm}/{name}")
                    gradient_norms[name] = magnitude
            values = torch.stack(monitors).mean(0).tolist()
            record = dict(step=step + 1, lr=scheduler.get_last_lr()[0], gradient_norm=float(norm),
                          **dict(zip(("total", *terms), values, strict=True)))
            log.append(record)
            print(arm, record, flush=True)
        optimizer.step()
        scheduler.step()
    if not all(bool(p.isfinite().all()) for p in model.parameters()):
        raise FloatingPointError(f"Nonfinite frozen {arm} parameters")
    return model.eval().requires_grad_(False), {
        "steps": cfg["steps"], "training_seconds": time.monotonic() - start,
        "effective_batch": batch, "microbatch": microbatch, "accumulation": batch // microbatch,
        "physical_fit_packets": n, "physical_packets_sampled": int((exposure.sum(0) > 0).sum()),
        "distinct_disturbed_views_sampled": int((exposure > 0).sum()),
        "disturbed_view_draws": int(exposure.sum()), "clean_draws": int(exposure.sum()),
        "initial_gradient_norms": gradient_norms, "loss_log": log,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
