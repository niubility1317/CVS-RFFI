"""Matched, source-IQ-only fitting for SharedIQRestorer."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main.shared_iq_restorer import SharedIQRestorer, delay_wave, power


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


def teacher_consistency(logits, target, active, temperature):
    log_probability = F.log_softmax(logits / temperature, dim=-1)
    packet = F.kl_div(log_probability, target, reduction="none").sum(-1) * temperature**2
    return (packet * active).mean()


def class_margin(logits, labels):
    selected = labels.unsqueeze(-1)
    chosen = logits.gather(-1, selected).squeeze(-1)
    competitor = logits.scatter(-1, selected, -torch.inf).amax(-1)
    return chosen - competitor


def paired_margin_target(clean_logits, disturbed_logits, cap):
    labels = clean_logits.argmax(-1)
    disturbed_labels = labels.expand(disturbed_logits.shape[:-1])
    already_correct = disturbed_logits.argmax(-1) == disturbed_labels
    return torch.where(already_correct, class_margin(disturbed_logits, disturbed_labels),
                       class_margin(clean_logits, labels)).clamp(0., cap)


def teacher_margin_loss(logits, labels, desired, active):
    return ((desired - class_margin(logits, labels)).relu() * active).mean()


def opposing_fraction(waveform, teacher, cap):
    dot = sum((w * t).sum() for w, t in zip(waveform, teacher, strict=True))
    norm = sum(t.square().sum() for t in teacher)
    return (-dot / norm.clamp_min(1e-20)).clamp(0., cap)


def capture_timing_target(clean, same_origin, lag):
    aligned_distance = power(clean - same_origin)
    delayed_distance = power(delay_wave(clean, lag) - same_origin)
    return delayed_distance < aligned_distance


def canonical_pair_reference(clean, reference, lag):
    shifted = capture_timing_target(clean, reference, lag)
    return torch.where(shifted, delay_wave(reference, -lag), reference)


def waveform_damage(received, same_origin):
    observed_power, clean_power = power(received), power(same_origin)
    inner = (received * same_origin.conj()).mean(dim=-1, keepdim=True).abs()
    coherence = inner / (observed_power * clean_power).clamp_min(1e-24).sqrt()
    distance = (2. * (1. - coherence).clamp_min(0.)).sqrt().clamp(max=1.)
    return torch.where((observed_power < 1e-12) & (clean_power < 1e-12), 0., distance)


def paired_carrier_offset(received, same_origin, max_cycles, min_coherence_gain):
    cross = received * same_origin.conj()
    size = cross.shape[-1]
    freq = torch.fft.fftfreq(4 * size, device=cross.device, dtype=cross.real.dtype)
    response = torch.fft.fft(cross, n=len(freq)).abs()
    allowed = freq.abs() * size <= max_cycles
    strongest = response.masked_fill(~allowed, -torch.inf).argmax(-1, keepdim=True)
    improvement = (response.gather(-1, strongest) - response[:, :1]) / cross.abs().sum(-1, keepdim=True).clamp_min(1e-8)
    return torch.where(improvement >= min_coherence_gain, freq[strongest], 0.)


def carrier_frame(reference, carrier_offset):
    position = torch.arange(reference.shape[-1], device=reference.device, dtype=reference.real.dtype)
    angle = 2. * math.pi * carrier_offset * position
    return reference * torch.polar(torch.ones_like(angle), angle)


def phase_supervision_loss(model, result, clean, same_origin):
    with torch.no_grad():
        reference = torch.cat((same_origin, clean)) / result.scale
        anchor = result.received
        valid = torch.ones_like(anchor.real, dtype=torch.bool)
        if result.timing is not None:
            timing = result.timing
            reference, anchor = timing.advance(reference), timing.advance(anchor)
            positions = torch.arange(anchor.shape[-1], device=anchor.device)
            valid = positions < anchor.shape[-1] - timing.lag * timing.gate
        target = phase_align(reference * valid, anchor * valid)
    losses = []
    for module, stage in zip(model.phase, result.stages, strict=True):
        current, innovation, strength = stage.phase_inputs
        rotated = module(current, innovation, strength)
        magnitude = current.abs() * target.abs()
        error = magnitude - (rotated * target.conj()).real
        losses.append((error.sum(-1) / magnitude.sum(-1).clamp_min(1e-8)).mean())
    return torch.stack(losses).mean()


def objective(model, clean, disturbed, weights, *, waveform_reference=None, guidance=None, desired_margin=None,
              carrier_offset=None, damage_in_carrier_frame=False):
    same_origin = clean if waveform_reference is None else waveform_reference
    reference = same_origin if carrier_offset is None else carrier_frame(same_origin, carrier_offset)
    supervise_phase = "phase_supervision" in weights
    result = model.restore(torch.cat((disturbed, clean)), supervise_phase=supervise_phase)
    n = len(clean)
    restored, preserved = result.restored.split(n)
    if result.damage is not None:
        damage_target = waveform_damage(disturbed, reference if damage_in_carrier_frame else same_origin)
    if result.timing is not None:
        timing_target = capture_timing_target(clean, same_origin, result.timing.lag)
    if supervise_phase:
        phase_loss = phase_supervision_loss(model, result, clean, reference)
    if result.timing is not None:
        reference = clean
        if carrier_offset is not None:
            reference = carrier_frame(reference, carrier_offset)
    fft_output = torch.fft.fft(restored, norm="ortho").abs().log1p()
    fft_clean = torch.fft.fft(reference, norm="ortho").abs().log1p()
    ideal = phase_align(reference, disturbed) / result.scale[:n]
    quiet = clean / result.scale[n:]
    observed = result.received[:n]
    valid = None
    if result.action is not None:
        if result.timing is not None:
            ideal = reference / result.scale[:n]
        ideal, quiet = result.action.apply(torch.cat((ideal, quiet))).split(n)
        if result.timing is not None:
            if carrier_offset is not None:
                # The synthetic reflected prefix does not commute with a linear phase ramp.
                prefix = result.timing.lag * result.timing.gate[:n] * (carrier_offset != 0.)
                valid = torch.arange(ideal.shape[-1], device=ideal.device) >= prefix
                ideal = phase_align(ideal * valid, observed * valid)
            else:
                ideal = phase_align(ideal, observed)
    if valid is None:
        observation = power(observed - ideal).mean()
    else:
        observation = (((observed - ideal).abs().square() * valid).sum(-1) / valid.sum(-1)).mean()
    early = (result.coarse, *(stage.restored for stage in result.stages[:-1]))
    terms = dict(
        reconstruction=fit_error(restored, reference),
        spectrum=F.smooth_l1_loss(fft_output, fft_clean),
        coarse=fit_error(result.coarse[:n], reference),
        stage_one=fit_error(result.stages[0].restored[:n], reference),
        clean_identity=(power(preserved - clean) / power(clean).clamp_min(1e-8)).mean(),
        stage_identity=torch.stack([(power(w[n:] - clean) / power(clean).clamp_min(1e-8)).mean()
                                    for w in early]).mean(),
        observation=observation,
        clean_observation=power(result.received[n:] - quiet).mean(),
    )
    if result.timing is not None:
        target = torch.cat((timing_target, torch.zeros_like(timing_target))).to(result.timing.logit.dtype)
        terms["timing"] = F.binary_cross_entropy_with_logits(result.timing.logit, target)
    if result.damage is not None:
        perturbed_damage, clean_damage = result.damage.split(n)
        clean_weight = model.settings["repair"].get("clean_weight", 2.)
        terms["damage"] = F.mse_loss(perturbed_damage, damage_target) + clean_weight * clean_damage.square().mean()
    if supervise_phase:
        terms["phase_supervision"] = phase_loss
    loss = sum(weight * terms[name] for name, weight in weights.items())
    if guidance is not None:
        reader, target, clean_active, disturbed_active, policy = guidance
        noisy_logits, clean_logits = reader(result.restored).split(n)
        if desired_margin is None:
            terms["teacher_disturbed"] = teacher_consistency(noisy_logits, target, disturbed_active, policy["temperature"])
        else:
            terms["teacher_disturbed"] = teacher_margin_loss(noisy_logits, target.argmax(-1), desired_margin, disturbed_active)
        terms["teacher_clean"] = teacher_consistency(clean_logits, target, clean_active, policy["temperature"])
        loss = loss + policy["disturbed_weight"] * terms["teacher_disturbed"] + policy["clean_weight"] * terms["teacher_clean"]
    return loss, terms


def fit(arm, recipe, clean, disturbed, groups, microbatch, seed, *, reader=None, waveform_reference=None):
    cfg = recipe["optimizer"]
    batch = cfg["effective_batch"]
    if cfg["name"] != "AdamW" or cfg["freeze"] != "last_update" or batch % microbatch:
        raise ValueError("Expected last-update AdamW with exact gradient accumulation")
    if disturbed.shape != (2, *clean.shape):
        raise ValueError("Expected exactly two native disturbed views per physical row")
    if waveform_reference is not None and waveform_reference.shape != disturbed.shape:
        raise ValueError("Every disturbed view needs a same-origin waveform reference")
    if ("timing_delay" in recipe["model"] or "repair" in recipe["model"]) and waveform_reference is None:
        raise ValueError("Timing and damage supervision need same-origin clean IQ references")
    if "carrier_gauge" in recipe and waveform_reference is None:
        raise ValueError("The carrier-equivalent target needs same-origin clean IQ references")
    damage_in_carrier_frame = recipe.get("damage_in_carrier_frame", False)
    if damage_in_carrier_frame and "carrier_gauge" not in recipe:
        raise ValueError("Carrier-equivalent damage requires the paired carrier frame")
    torch.manual_seed(seed)
    model = SharedIQRestorer(recipe["model"], arm).to(clean.device)
    projection_cap = recipe.get("proposal_gradient_projection", 0.) if reader is not None else 0.
    proposal_groups = {}
    if projection_cap:
        if not 0. < projection_cap <= 1. or model.spectral is None:
            raise ValueError("Proposal projection expects the coupled arm and a cap in (0, 1]")
        proposal_groups = {name: tuple(getattr(model, name).parameters()) for name in ("temporal", "spectral")}
    proposal_parameters = tuple(p for group in proposal_groups.values() for p in group)
    projection_stats = torch.zeros((len(proposal_groups), 2), device=clean.device)
    if "phase_supervision" in recipe["loss"] and (model.phase is None or model.phase_domain != "time"):
        raise ValueError("Direct phase supervision expects the native time-domain phase proposal")
    parameters = model.parameters()
    if "timing_lr_scale" in cfg:
        if model.timing is None:
            raise ValueError("A separate timing learning rate requires the timing estimator")
        timing_parameters = tuple(model.timing.parameters())
        timing_ids = {id(p) for p in timing_parameters}
        parameters = [
            {"params": [p for p in model.parameters() if id(p) not in timing_ids]},
            {"params": timing_parameters, "lr": cfg["learning_rate"] * cfg["timing_lr_scale"]},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if "timing_lr_scale" in cfg:
        minimum_ratio = cfg["min_learning_rate"] / cfg["learning_rate"]

        def cosine_fraction(step):
            return minimum_ratio + (1 - minimum_ratio) * (1 + math.cos(math.pi * step / cfg["steps"])) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_fraction)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["steps"], eta_min=cfg["min_learning_rate"])
    rng = np.random.default_rng(recipe["sampling"]["batch_seed"])
    n = len(clean)
    exposure = np.zeros((2, n), dtype=np.int32)
    gradient_norms = {}
    log = []
    start = time.monotonic()
    accepted, teacher_reads, paired_reads, disturbed_reads = 0, 0, 0, 0
    target, active_rows, active_views = None, None, None
    paired_margins = None
    preserve_views, correct_views = [], []
    target_seconds = 0.
    if reader is not None:
        policy = recipe["teacher"]
        pair_lag = None
        if policy.get("canonical_pair_admission", False):
            if model.timing is None or not policy.get("paired_decision_agreement", False):
                raise ValueError("Canonical pair admission requires timing and paired decision agreement")
            pair_lag = min(model.timing.delay, clean.shape[-1] // 2)
        with torch.no_grad():
            scores = torch.cat([reader(x) for x in clean.split(policy["clean_batch"])])
            if not bool(scores.isfinite().all()):
                raise FloatingPointError("Nonfinite clean teacher logits")
            active_rows = scores.softmax(-1).amax(-1) >= policy["minimum_confidence"]
            target = (scores / policy["temperature"]).softmax(-1)
            accepted = int(active_rows.sum())
            teacher_reads = len(scores)
            if not accepted:
                raise ValueError("No permitted source-U clean pair met the teacher confidence requirement")
            active_views = active_rows.expand(disturbed.shape[:2])
            if policy.get("paired_decision_agreement", False):
                if waveform_reference is None:
                    raise ValueError("Paired decision admission requires the same-origin reference for each view")
                same_origin_scores = []
                chunk = policy["clean_batch"]
                for reference in waveform_reference:
                    paired_chunks = zip(clean.split(chunk), reference.split(chunk), strict=True)
                    same_origin_scores.append(torch.cat([
                        reader(x if pair_lag is None else canonical_pair_reference(y, x, pair_lag))
                        for y, x in paired_chunks
                    ]))
                paired_scores = torch.stack(same_origin_scores)
                if paired_scores.shape != (len(disturbed), *scores.shape) or not bool(paired_scores.isfinite().all()):
                    raise FloatingPointError("Invalid frozen teacher logits for same-origin paired references")
                probabilities = paired_scores.softmax(-1)
                active_views = (active_views & (probabilities.amax(-1) >= policy["minimum_confidence"])
                                & (paired_scores.argmax(-1) == scores.argmax(-1)))
                paired_reads = paired_scores.shape[0] * paired_scores.shape[1]
                teacher_reads += paired_reads
                if not bool(active_views.any()):
                    raise ValueError("No paired source-U reference has an admissible teacher decision")
            if "paired_margin_cap" in policy:
                disturbed_scores = torch.stack([
                    torch.cat([reader(x) for x in view.split(policy["clean_batch"])]) for view in disturbed
                ])
                if disturbed_scores.shape != (len(disturbed), *scores.shape) or not bool(disturbed_scores.isfinite().all()):
                    raise FloatingPointError("Invalid frozen teacher logits for raw disturbed IQ")
                paired_margins = paired_margin_target(scores, disturbed_scores, policy["paired_margin_cap"])
                raw_agrees = disturbed_scores.argmax(-1) == scores.argmax(-1)
                preserve_views = (active_views & raw_agrees).sum(-1).tolist()
                correct_views = (active_views & ~raw_agrees).sum(-1).tolist()
                disturbed_reads = disturbed_scores.shape[0] * disturbed_scores.shape[1]
                teacher_reads += disturbed_reads
        target_seconds = time.monotonic() - start
    carrier_offsets = None
    if "carrier_gauge" in recipe:
        with torch.no_grad():
            carrier_offsets = torch.stack([
                torch.cat([paired_carrier_offset(x, y, **recipe["carrier_gauge"])
                           for x, y in zip(noisy.split(batch), reference.split(batch), strict=True)])
                for noisy, reference in zip(disturbed, waveform_reference, strict=True)
            ])
    guided_exposure = 0
    for step in range(cfg["steps"]):
        positions, views = schedule_batch(rng, groups, n // groups, batch)
        np.add.at(exposure, (views, positions), 1)
        rows = tensor(positions.astype(np.int64, copy=False), clean.device)
        view_index = tensor(views.astype(np.int64, copy=False), clean.device)
        inputs = disturbed[view_index, rows]
        samples = clean[rows]
        references = samples if waveform_reference is None else waveform_reference[view_index, rows]
        optimizer.zero_grad(set_to_none=True)
        snapshot = step == 0 or (step + 1) % 40 == 0 or step + 1 == cfg["steps"]
        monitors = []
        waveform_grad = [torch.zeros_like(p) for p in proposal_parameters]
        teacher_grad = [torch.zeros_like(p) for p in proposal_parameters]
        contribution = microbatch / batch
        micros = zip(samples.split(microbatch), inputs.split(microbatch), references.split(microbatch),
                     rows.split(microbatch), view_index.split(microbatch), strict=True)
        for x, y, clean_reference, positions, views_in_batch in micros:
            guidance = None if reader is None else (
                reader, target[positions], active_rows[positions], active_views[views_in_batch, positions], policy)
            desired_margin = None if paired_margins is None else paired_margins[views_in_batch, positions]
            offset = None if carrier_offsets is None else carrier_offsets[views_in_batch, positions]
            loss, terms = objective(model, x, y, recipe["loss"], waveform_reference=clean_reference,
                                    guidance=guidance, desired_margin=desired_margin, carrier_offset=offset,
                                    damage_in_carrier_frame=damage_in_carrier_frame)
            if proposal_parameters:
                waveform = sum(recipe["loss"][name] * terms[name] for name in ("reconstruction", "spectrum", "stage_one"))
                guided = policy["disturbed_weight"] * terms["teacher_disturbed"]
                for value, aggregate in ((waveform, waveform_grad), (guided, teacher_grad)):
                    gradients = torch.autograd.grad(value, proposal_parameters, retain_graph=True)
                    for accumulated, gradient in zip(aggregate, gradients, strict=True):
                        accumulated.add_(gradient, alpha=contribution)
            (loss * contribution).backward()
            if snapshot:
                monitors.append(torch.stack([loss.detach(), *(v.detach() for v in terms.values())]))
        cursor = 0
        for j, parameters in enumerate(proposal_groups.values()):
            subset = slice(cursor, cursor + len(parameters))
            waveform, teacher = waveform_grad[subset], teacher_grad[subset]
            coefficient = opposing_fraction(waveform, teacher, projection_cap)
            for parameter, direction in zip(parameters, teacher, strict=True):
                parameter.grad.add_(coefficient * direction)
            projection_stats[j, 0] += coefficient > 0.
            projection_stats[j, 1] += coefficient
            cursor = subset.stop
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
            rates = scheduler.get_last_lr()
            record = dict(step=step + 1, lr=rates[0], gradient_norm=float(norm),
                          **dict(zip(("total", *terms), values, strict=True)))
            if len(rates) > 1:
                record["timing_lr"] = rates[1]
            log.append(record)
            print(arm, record, flush=True)
        optimizer.step()
        scheduler.step()
    if reader is not None:
        guided_exposure = int(exposure[np.asarray(active_views.tolist(), dtype=bool)].sum())
        teacher_reads += 2 * int(exposure.sum())
    if not all(bool(p.isfinite().all()) for p in model.parameters()):
        raise FloatingPointError(f"Nonfinite frozen {arm} parameters")
    return model.eval().requires_grad_(False), {
        "steps": cfg["steps"], "training_seconds": time.monotonic() - start,
        "effective_batch": batch, "microbatch": microbatch, "accumulation": batch // microbatch,
        "physical_fit_packets": n, "physical_packets_sampled": int((exposure.sum(0) > 0).sum()),
        "distinct_disturbed_views_sampled": int((exposure > 0).sum()),
        "disturbed_view_draws": int(exposure.sum()), "clean_draws": int(exposure.sum()),
        "initial_gradient_norms": gradient_norms, "loss_log": log,
        "teacher_qualified_source_packets": accepted, "teacher_qualified_disturbed_draws": guided_exposure,
        "teacher_qualified_views": active_views.sum(1).tolist() if active_views is not None else [],
        "teacher_paired_reference_forward_packets": paired_reads,
        "teacher_raw_disturbed_forward_packets": disturbed_reads,
        "teacher_margin_preserve_views": preserve_views, "teacher_margin_correct_views": correct_views,
        "proposal_projection": {k: dict(active_updates=int(n), mean_coefficient=total / cfg["steps"])
                                for k, (n, total) in zip(proposal_groups, projection_stats.tolist(), strict=True)},
        "teacher_forward_packets": teacher_reads, "teacher_clean_cache_seconds": target_seconds,
        "carrier_equivalent_views": (carrier_offsets != 0).sum((1, 2)).tolist() if carrier_offsets is not None else [],
        "parameters": sum(p.numel() for p in model.parameters()),
    }
