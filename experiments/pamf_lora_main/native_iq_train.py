"""Source-only LoRa fitting with native I/Q inputs and fixed source scoring."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import cis_comparison_train as common
from . import native_iq_models as models
from . import ra_author_pl as base
from .native_iq_inputs import METHODS, iq_tensor


BUDGETS = {"riei": (100, 32, .0001, 1), "drift": (100, 32, .0001, 1),
           "ibrff": (200, 32, .001, 2), "sdg": (200, 32, .001, 1),
           "star_b": (100, 16, .001, 1)}
SEED = 2026092702
THRESHOLD = .95


def configure_common():
    # Reuse the original method-specific losses and alternating update without
    # its CIS-only input adapter. Each worker is a separate Python process.
    common.models = models
    common.THRESHOLD = THRESHOLD


def sample_iq(data, indices, method, device):
    if torch.is_tensor(data) and method == "star_b":
        if isinstance(indices, slice):
            return data[indices].to(device)
        return data.index_select(0, torch.tensor(indices.tolist(), device=data.device)).to(device)
    return iq_tensor(np.asarray(data[indices]).copy(), method, device)


def _subset(y, rx, n=10):
    rng = np.random.default_rng(392005)
    groups = [np.flatnonzero((y == tx) & (rx == receiver))
              for receiver in range(5) for tx in range(10)]
    if any(len(group) < n for group in groups):
        raise ValueError("Source TX/RX stratum is incomplete")
    return np.concatenate([rng.choice(group, n, replace=False) for group in groups])


def _sdg_augment(data, indices, device):
    from util import augmentation
    from experiments.practical_full_2x2.author_imports import compatible_sdg_author
    compatible_sdg_author(augmentation)
    packets = np.asarray(data[indices]).copy()
    iq = np.stack((packets.real, packets.imag), axis=1).astype(np.float32)
    iq /= np.sqrt(np.mean(np.sum(iq * iq, axis=1), axis=1))[:, None, None]
    augmented = []
    for item in iq:
        operation = augmentation.augmentations[np.random.randint(len(augmentation.augmentations))]
        transformed = np.asarray(operation(item.copy()), dtype=np.float32)
        if transformed.shape != (2, 8192) or not np.isfinite(transformed).all():
            raise ValueError("SDG augmentation must preserve a finite 2x8192 view")
        augmented.append(transformed)
    stacked = np.ascontiguousarray(np.stack(augmented), dtype=np.float32)
    return torch.frombuffer(stacked, dtype=torch.float32).reshape(stacked.shape).to(device)


def _drift_noise(x):
    snr = 20. + 20. * torch.rand(len(x), device=x.device)
    sigma = (0.5 / torch.pow(10., snr / 10.)).sqrt()[:, None, None]
    return x + torch.randn_like(x) * sigma


@torch.no_grad()
def validate(model, method, rows, indices, device, batch=None):
    x, y, _ = rows
    batch = batch or (4 if method == "sdg" else 32)
    model.eval()
    total_loss = correct = 0
    for start in range(0, len(indices), batch):
        ids = indices[start:start + batch]
        logits = models.identity(model, method, sample_iq(x, ids, method, device))
        labels = base._tensor_labels(y[ids], device)
        if logits.shape != (len(ids), 10) or not torch.isfinite(logits).all():
            raise FloatingPointError("Malformed or nonfinite source logits")
        correct += int((logits.argmax(1) == labels).sum())
        total_loss += float(F.cross_entropy(logits, labels, reduction="sum"))
    return dict(n=len(indices), correct=correct, accuracy=correct / len(indices), nll=total_loss / len(indices))


def _optimizers(model, method, lr):
    if method == "riei":
        return (torch.optim.Adam(list(model.ec.parameters()) + list(model.rc.parameters()), lr=lr),
                torch.optim.Adam(model.fed.parameters(), lr=lr))
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4 if method == "drift" else 0.), None


def _scheduler(optimizer, method, config):
    if method != "ibrff":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.get("ibrff_lr_factor", .1),
        patience=config.get("ibrff_lr_patience", 5), min_lr=config.get("ibrff_lr_min", 1e-6))


def _riei_epoch_lr(base_lr, epoch, epochs, floor_ratio):
    progress = (epoch - 1) / max(1, epochs - 1)
    return base_lr * (floor_ratio + (1. - floor_ratio) * .5 * (1. + math.cos(math.pi * progress)))


def train(config, device="cuda:0"):
    if config["method"] == "star_b":
        return train_star(config, device)
    configure_common()
    base._numerics()
    method, seed = config["method"], config["seed"]
    epochs, batch, lr, stages = BUDGETS[method]
    data, satellite = common._source(config)
    x, y, rx = data["L_s"]
    u = data["U_s"][0]
    valid = data["V"]
    l_sample = _subset(y, rx)
    v_sample = _subset(valid[1], valid[2])
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    root = Path(config["run_root"]) / "F" / f"{method}-{seed}"
    root.mkdir(parents=True, exist_ok=False)
    base._write(root / "resolved_config.json", dict(config, epochs_per_stage=epochs, stages=stages,
        batch_size=batch, lr=lr, input_shape=[2, config.get("input_samples", 8192 if method == "sdg" else 256)],
        pl_threshold=THRESHOLD, pl_last_epochs=16, satellite_weight=.5,
        satellite_label_smoothing=.01, validation_subset_per_tx_rx=10,
        source_selection="minimum subset NLL for intermediate stage; maximum subset accuracy then NLL for final stage; last 16 epochs",
        drift_dropout=.2 if method == "drift" else None,
        drift_weight_decay=1e-4 if method == "drift" else None,
        drift_clean_awgn_db=[20, 40] if method == "drift" else None,
        sdg_augmentation_depth=[1, 0] if method == "sdg" else None, initialization="scratch"))
    model = models.build(method, config).to(device)
    tool = common._native_tools(method, config)
    if method == "sdg":
        tool = tool.to(device)
    started = time.monotonic()
    trained_seen = trained_accepted = trajectory_seen = trajectory_accepted = 0
    for stage in range(1, stages + 1):
        if stage > 1:
            parent = base._load(root / f"stage{stage - 1}.pt", device)
            model.load_state_dict(parent["state_dict"], strict=True)
            trajectory_seen, trajectory_accepted = parent["U_seen"], parent["U_accepted"]
        opt, encoder = _optimizers(model, method, lr)
        scheduler = _scheduler(opt, method, config)
        best = None
        with (root / f"epochs-stage{stage}.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, epochs + 1):
                if method == "riei" and config.get("riei_cosine_schedule", False):
                    epoch_lr = _riei_epoch_lr(lr, epoch, epochs, config["riei_lr_floor_ratio"])
                    for optimizer in (opt, encoder):
                        for group in optimizer.param_groups:
                            group["lr"] = epoch_lr
                order = rng.permutation(len(x))
                losses = []
                epoch_seen = epoch_accepted = 0
                for start in range(0, len(order), batch):
                    ids = order[start:start + batch]
                    if len(ids) < 2:
                        continue
                    clean = sample_iq(x, ids, method, device)
                    if method == "drift":
                        clean = _drift_noise(clean)
                    aug = _sdg_augment(x, ids, device) if method == "sdg" else None
                    sat = sample_iq(satellite[(epoch - 1) % 2], ids, method, device)
                    labels = base._tensor_labels(y[ids], device)
                    receivers = base._tensor_labels(rx[ids], device)
                    unsup = None
                    if epoch > epochs - 16:
                        ui = rng.choice(len(u), size=len(ids), replace=False)
                        unsup = sample_iq(u, ui, method, device)
                        epoch_seen += len(ui)
                    loss, accepted = common._step(model, method, clean, aug, sat, labels, receivers,
                                                   unsup, opt, encoder, stage, tool)
                    epoch_accepted += accepted
                    losses.append(loss)
                trained_seen += epoch_seen
                trained_accepted += epoch_accepted
                trajectory_seen += epoch_seen
                trajectory_accepted += epoch_accepted
                train_metrics = validate(model, method, data["L_s"], l_sample, device)
                val_metrics = validate(model, method, valid, v_sample, device)
                if scheduler and epoch >= 25:
                    scheduler.step(val_metrics["nll"])
                if epoch > epochs - 16:
                    ranking = (-val_metrics["nll"],) if stage < stages else (val_metrics["correct"], -val_metrics["nll"])
                    if best is None or ranking > best:
                        common._save(root / f"stage{stage}.pt", model, config, stage, epoch,
                                     val_metrics, trajectory_seen, trajectory_accepted)
                        best = ranking
                entry = dict(stage=stage, epoch=epoch, loss=float(np.mean(losses)), train_500=train_metrics,
                             validation_500=val_metrics, U_seen=epoch_seen, U_accepted=epoch_accepted,
                             lr=opt.param_groups[0]["lr"])
                log.write(json.dumps(entry, allow_nan=False) + "\n")
                log.flush()
                print("NATIVE_IQ_EPOCH", method, seed, stage, epoch,
                      "L", train_metrics["correct"], "V", val_metrics["correct"],
                      "PL", epoch_accepted, "/", epoch_seen, flush=True)
    chosen = base._load(root / f"stage{stages}.pt", device)
    model.load_state_dict(chosen["state_dict"], strict=True)
    train_full = validate(model, method, data["L_s"], np.arange(len(x)), device)
    validation = validate(model, method, valid, np.arange(len(valid[0])), device)
    base._write(root / "complete.json", dict(status="SOURCE_FROZEN", method=method, seed=seed,
        checkpoint=f"stage{stages}.pt", epoch=chosen["epoch"], train=train_full, validation=validation,
        selection_subset=chosen["validation"], selected_U_seen=chosen["U_seen"],
        selected_U_accepted=chosen["U_accepted"], training_U_seen=trained_seen,
        training_U_accepted=trained_accepted, target_reads=0, U_truth_reads=0,
        seconds=time.monotonic() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None))


@torch.no_grad()
def _star_reestimate(model, clean, satellite, device):
    from experiments.star_pamf_practical.training import encode_bank
    from experiments.star_pamf_practical.view_bn import ViewBatchNorm, view_context
    model.eval()
    banks = [layer for layer in model.encoder.modules() if isinstance(layer, ViewBatchNorm)]
    order = np.random.default_rng(92001).permutation(len(clean))
    for bank, packets in (("clean", clean), ("sg", satellite)):
        with view_context(model.encoder, bank):
            for layer in banks:
                layer.reset_bank()
                layer.momentum = None
                layer.train()
            draws = packets if isinstance(packets, tuple) else (packets,)
            for draw in draws:
                for start in range(0, len(clean), 16):
                    ids = order[start:start + 16]
                    model.encoder(encode_bank(sample_iq(draw, ids, "star_b", device), bank))
    for layer in banks:
        layer.momentum = .1
    model.eval()


@torch.no_grad()
def _star_calibrate(model, validation, device):
    from experiments.star_pamf_practical.temperature import fit_temperature
    x, y, _ = validation
    logits = []
    for start in range(0, len(x), 32):
        ids = slice(start, min(start + 32, len(x)))
        logits.append(models.identity(model, "star_b", sample_iq(x, ids, "star_b", device)).cpu())
    return fit_temperature(torch.cat(logits), torch.tensor(y.tolist(), dtype=torch.long))


def _star_view(clean, satellite, probability, rng):
    mask = rng.random(len(clean)) < probability
    active = torch.tensor(mask.tolist(), device=clean.device)
    return torch.where(active[:, None, None], satellite, clean), int(mask.sum())


def _star_optimizers(model, discriminator, cfg, config):
    return (torch.optim.Adam(model.parameters(), lr=cfg.lr_model,
                             weight_decay=config.get("star_model_weight_decay", 0.)),
            torch.optim.Adam(discriminator.parameters(), lr=cfg.lr_domain))


@torch.no_grad()
def _star_teacher_cache(teacher, packets, temperature, device, batch_size):
    """Only the clean, deterministic, frozen-teacher prediction is reusable."""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("STAR probability cache requires a frozen eval teacher")
    table = []
    for start in range(0, len(packets), batch_size):
        iq = sample_iq(packets, slice(start, start + batch_size), "star_b", device)
        logits = models.identity(teacher, "star_b", iq)
        table.append((logits.float() / temperature).softmax(1))
    probs = torch.cat(table)
    if probs.shape != (len(packets), 10) or not torch.isfinite(probs).all():
        raise FloatingPointError("Invalid STAR source-U probabilities")
    return probs


def train_star(config, device):
    from copy import deepcopy
    from experiments.practical_full_2x2.cache import probability
    from experiments.star_pamf_practical import training as star
    from experiments.star_pamf_practical.model import Domain_Classifier
    from experiments.star_pamf_practical.schedule import smooth_lr_factor, update_inference_ema

    base._numerics()
    data, satellite = common._source(config)
    u_root = Path(config["u_satellite_root"])
    metadata = base._read(u_root / "star_u_satellite_source.json")
    if (metadata["role"] != "U_s" or metadata["status"] != "SOURCE_READY"
            or metadata["target_reads"] or metadata["U_truth_reads"]):
        raise ValueError("STAR B requires its source-only U satellite cache")
    x, y, rx = data["L_s"]
    u, _, urx = data["U_s"]
    u_sat = np.load(u_root / "U_s_satellite_raw.npy", mmap_mode="r", allow_pickle=False)
    if u_sat.shape != (len(u), 8192) or u_sat.dtype != np.complex64:
        raise ValueError("Wrong STAR B U satellite cache shape")
    cfg = replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                  label_batch=16, unlabeled_batch=32)
    seed = config["seed"]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    root = Path(config["run_root"]) / "F" / f"star_b-{seed}"
    root.mkdir(parents=True, exist_ok=False)
    base._write(root / "resolved_config.json", dict(config, recipe=asdict(cfg), initialization="scratch",
        input_shape=[2, config.get("input_samples", 256)],
        native_star_encoding=[2, config.get("star_encoding_samples", 2048)], validation_subset_per_tx_rx=10,
        source_L_satellite="W24 two native draws", source_U_satellite="W24-family source-U draw"))
    model = models.build("star_b", config).to(device)
    discriminator = Domain_Classifier(5).to(device)
    opt, domain_opt = _star_optimizers(model, discriminator, cfg, config)
    sampler = common._star_sampler(y, rx, cfg.smooth_batch_seed)
    l_sample, v_sample = _subset(y, rx), _subset(data["V"][1], data["V"][2])
    teacher = average = teacher_cache = None
    temperature = 1.
    seen = accepted_total = 0
    started = time.monotonic()
    noise_rng = None
    fresh = None
    if config.get("star_fresh_probability"):
        from .star_sg_diversity import SourceChannel
        fresh = SourceChannel(config["star_sg100"], device, seed)
    if config.get("star_cache_source_iq"):
        from .star_sg100 import cache_iq, noise_view
        # Keep normalization on the same device, in the same 256-packet blocks.
        host = config.get("star_host_iq_cache", False)
        x, u = cache_iq(x, device, host=host), cache_iq(u, device, host=host)
        satellite = tuple(cache_iq(draw, device, host=host) for draw in satellite)
        u_sat = cache_iq(u_sat, device, host=host)
        if config.get("star_sg_noise_db"):
            noise_rng = torch.Generator(device=device).manual_seed(seed + 500)
        print("STAR_SOURCE_CACHE", len(x), len(u), time.monotonic() - started, flush=True)
    with (root / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, cfg.epochs + 1):
            epoch_start = time.monotonic()
            model.train()
            sampler.set_epoch(epoch)
            labeled = np.asarray(list(sampler))
            unlabeled = np.random.default_rng(cfg.smooth_batch_seed + epoch).permutation(len(u))
            rng = np.random.default_rng(cfg.practical_application_seed + epoch)
            p = 1.0 if config.get("star_sg_always_active") else probability((epoch - 1) / cfg.epochs)
            factor = smooth_lr_factor(epoch, cfg)
            opt.param_groups[0]["lr"] = cfg.lr_model * factor
            domain_opt.param_groups[0]["lr"] = cfg.lr_domain * factor
            epoch_seen = epoch_accepted = active_l = active_u = 0
            fresh_l = fresh_u = 0
            losses = []
            for step, start in enumerate(range(0, len(labeled), cfg.label_batch)):
                li = labeled[start:start + cfg.label_batch]
                ui = unlabeled[step * cfg.unlabeled_batch:(step + 1) * cfg.unlabeled_batch]
                if len(ui) != cfg.unlabeled_batch or len(li) < 2:
                    raise ValueError("STAR B fixed batches require enough source samples")
                lx = sample_iq(x, li, "star_b", device)
                ls, lc = _star_view(lx, sample_iq(satellite[(epoch - 1) % 2], li, "star_b", device), p, rng)
                ux = sample_iq(u, ui, "star_b", device)
                us, uc = _star_view(ux, sample_iq(u_sat, ui, "star_b", device), p, rng)
                if fresh is not None:
                    ls, nl = fresh.mix(lx, ls)
                    us, nu = fresh.mix(ux, us)
                    fresh_l = fresh_l + nl
                    fresh_u = fresh_u + nu
                if noise_rng is not None:
                    ls, us = noise_view(ls, noise_rng), noise_view(us, noise_rng)
                opt.zero_grad(set_to_none=True)
                domain_opt.zero_grad(set_to_none=True)
                loss, accepted = star.objective(model, discriminator,
                    (lx, ls, base._tensor_labels(y[li], device)),
                    (ux, us, base._tensor_labels(urx[ui], device)), teacher, temperature, epoch, cfg,
                    labeled_receivers=base._tensor_labels(rx[li], device),
                    teacher_prob=(None if teacher_cache is None else
                                  teacher_cache[torch.tensor(ui.tolist(), device=device)]))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite STAR B loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                opt.step()
                domain_opt.step()
                if epoch >= cfg.average_from:
                    average = update_inference_ema(average, model, cfg.average_decay)
                if config.get("star_cache_frozen_u") and epoch == 1 and step in (24, 99):
                    print("STAR_FIRST_EPOCH", step + 1, "steps",
                          round(time.monotonic() - epoch_start, 2), "seconds", flush=True)
                epoch_seen += len(ui)
                epoch_accepted += accepted.detach()
                active_l += lc
                active_u += uc
                losses.append(loss.detach())
            # Transfer diagnostics once per epoch, leaving the finite-loss check per step.
            losses = torch.stack(losses).cpu().tolist()
            epoch_accepted = int(epoch_accepted)
            seen += epoch_seen
            accepted_total += epoch_accepted
            if epoch == cfg.frozen_teacher_epoch:
                teacher = deepcopy(model).eval().requires_grad_(False)
                _star_reestimate(teacher, x, satellite[0], device)
                temperature, calibration = _star_calibrate(teacher, data["V"], device)
                base._write(root / "source_teacher_calibration.json", calibration)
                if config.get("star_cache_frozen_u"):
                    teacher_cache = _star_teacher_cache(teacher, u, temperature, device, cfg.unlabeled_batch)
                    if config.get("star_paired_labeled"):
                        confidence, pseudo_id = teacher_cache.max(dim=1)
                        eligible = confidence >= cfg.pseudo_threshold
                        base._write(root / "source_teacher_gate.json", dict(
                            epoch=epoch, threshold=cfg.pseudo_threshold, temperature=temperature,
                            u_count=len(teacher_cache), teacher_eligible=int(eligible.sum()),
                            eligible_predictions=torch.bincount(pseudo_id[eligible], minlength=10).tolist(),
                            target_reads=0, U_truth_reads=0))
                    print("STAR_FROZEN_U_CACHE", len(teacher_cache), flush=True)
            train_metrics = validate(model, "star_b", data["L_s"], l_sample, device)
            val_metrics = validate(model, "star_b", data["V"], v_sample, device)
            entry = dict(epoch=epoch, loss=float(np.mean(losses)), train_500=train_metrics,
                         validation_500=val_metrics, U_seen=epoch_seen, U_accepted=epoch_accepted,
                         L_satellite_active=active_l, U_satellite_active=active_u,
                         L_online=int(fresh_l), U_online=int(fresh_u),
                         probability=p, lr=opt.param_groups[0]["lr"],
                         seconds=time.monotonic() - epoch_start)
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            print("NATIVE_IQ_EPOCH", "star_b", seed, 1, epoch,
                  "L", train_metrics["correct"], "V", val_metrics["correct"],
                  "PL", epoch_accepted, "/", epoch_seen, flush=True)
    if average is None:
        raise RuntimeError("Missing STAR B inference EMA")
    draws = (satellite[0], satellite[1]) if config.get("star_sg_both_draws") else satellite[0]
    _star_reestimate(average, x, draws, device)
    train_full = validate(average, "star_b", data["L_s"], np.arange(len(x)), device)
    validation = validate(average, "star_b", data["V"], np.arange(len(data["V"][0])), device)
    common._save(root / "stage1.pt", average, config, 1, cfg.epochs, validation, seen, accepted_total)
    base._write(root / "complete.json", dict(status="SOURCE_FROZEN", method="star_b", seed=seed,
        checkpoint="stage1.pt", epoch=cfg.epochs, train=train_full, validation=validation,
        selected_U_seen=seen, selected_U_accepted=accepted_total, training_U_seen=seen,
        training_U_accepted=accepted_total, target_reads=0, U_truth_reads=0,
        seconds=time.monotonic() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None))


def smoke(config, device="cpu"):
    """Exercise source L/U updates and checkpoint round trips for every row."""
    from copy import deepcopy
    from experiments.star_pamf_practical import training as star
    from experiments.star_pamf_practical.model import Domain_Classifier

    configure_common()
    base._numerics()
    data, satellite = common._source(config)
    x, y, rx = data["L_s"]
    indices = np.arange(4)
    labels = base._tensor_labels(y[indices], device)
    receivers = base._tensor_labels(rx[indices], device)
    u_receivers = base._tensor_labels(data["U_s"][2][indices], device)
    root = Path(config["run_root"]) / "smoke"
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    for method in METHODS:
        torch.manual_seed(SEED)
        model = models.build(method, config).to(device)
        clean = sample_iq(x, indices, method, device)
        sat = sample_iq(satellite[0], indices, method, device)
        unlabeled = sample_iq(data["U_s"][0], indices, method, device)
        if method == "star_b":
            cfg = replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                          label_batch=4, unlabeled_batch=4)
            discriminator = Domain_Classifier(5).to(device)
            opt = torch.optim.Adam(list(model.parameters()) + list(discriminator.parameters()), lr=.001)
            models.identity(model, method, clean)
            teacher = deepcopy(model).eval().requires_grad_(False)
            _star_reestimate(teacher, x[:4], satellite[0, :4], device)
            v_x, v_y, v_rx = data["V"]
            temperature, calibration = _star_calibrate(teacher, (v_x[:4], v_y[:4], v_rx[:4]), device)
            if calibration["samples"] != 4:
                raise ValueError("STAR B calibration smoke failed")
            loss, accepted = star.objective(model, discriminator, (clean, sat, labels),
                (unlabeled, unlabeled, u_receivers), teacher, temperature, 6, cfg,
                labeled_receivers=receivers)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite STAR source smoke loss")
            loss.backward()
            opt.step()
        else:
            tool = common._native_tools(method, config)
            if method == "sdg":
                tool = tool.to(device)
            opt, encoder = _optimizers(model, method, BUDGETS[method][2])
            augmented = _sdg_augment(x, indices, device) if method == "sdg" else None
            loss, accepted = common._step(model, method, clean, augmented, sat, labels, receivers,
                                          unlabeled, opt, encoder, BUDGETS[method][3], tool)
        path = root / f"{method}.pt"
        torch.save(dict(state_dict=model.state_dict(), target_reads=0, U_truth_reads=0), path)
        saved = base._load(path, device)
        restored = models.build(method, config).to(device).eval()
        restored.load_state_dict(saved["state_dict"], strict=True)
        with torch.no_grad():
            logits = models.identity(restored, method, clean)
        if logits.shape != (4, 10) or not torch.isfinite(logits).all():
            raise ValueError(f"{method} source checkpoint reload failed")
        results[method] = dict(input=list(clean.shape), logits=list(logits.shape),
                               accepted=int(accepted), loss=float(loss))
        print("NATIVE_IQ_SOURCE_SMOKE_PASS", method, results[method], flush=True)
    base._write(root / "complete.json", dict(status="PASS", methods=results,
                target_reads=0, U_truth_reads=0))


@torch.no_grad()
def predict(config):
    from .data import TARGET
    from .full_packet_data import LIMIT
    from .full_packet_views import native, target_contract

    base._numerics()
    target = Path(config["target_root"])
    target_contract(target)
    method, seed = config["method"], config["seed"]
    row = f"{method}-{seed}"
    root = Path(config["run_root"])
    folder = root / "F" / row
    record = base._read(folder / "complete.json")
    saved = base._load(folder / record["checkpoint"], "cpu")
    if (record["status"] != "SOURCE_FROZEN" or record["method"] != method or record["seed"] != seed
            or saved["method"] != method or saved["seed"] != seed or saved["epoch"] != record["epoch"]
            or saved["target_reads"] or saved["U_truth_reads"]):
        raise ValueError("Prediction requires the same source-frozen row")
    model = models.build(method, config).cuda().eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    out = root / "predictions" / row
    out.mkdir(parents=True, exist_ok=False)
    batch = 4 if method == "sdg" else 32
    for receiver in TARGET:
        packets = native(target, receiver, LIMIT)
        predicted = []
        for start in range(0, LIMIT, batch):
            ids = slice(start, min(start + batch, LIMIT))
            logits = models.identity(model, method, sample_iq(packets, ids, method, "cuda:0"))
            if logits.shape != (len(packets[ids]), 10) or not torch.isfinite(logits).all():
                raise FloatingPointError("Malformed blind target prediction")
            predicted.append(np.asarray(logits.argmax(1).cpu().tolist(), dtype=np.int16))
        np.save(out / f"{receiver}__clean__direct.npy", np.concatenate(predicted), allow_pickle=False)
        print("NATIVE_IQ_BLIND_PREDICTION", row, receiver, LIMIT, flush=True)
    base._write(out / "complete.json", dict(status="PREDICTIONS_FROZEN", seed=seed, variant=method,
        views=["clean"], receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False))
