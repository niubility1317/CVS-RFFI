"""Source-only fitting for the common-CIS LoRa comparison matrix."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import cis_comparison_models as models
from . import ra_author_pl as base

# Epoch budgets follow the earlier LoRa comparison records. A smaller batch
# accommodates the much longer 3276-position representation.
BUDGETS = {'resnet18': (50, 16, 2e-4, 1), 'riei': (100, 16, 1e-4, 1),
           'drift': (100, 16, 1e-4, 1), 'ibrff': (200, 16, 1e-3, 2),
           'sdg': (200, 8, 1e-3, 1), 'star_b': (100, 16, 1e-3, 1)}
THRESHOLD = 0.8
VALIDATE_FINAL = 4


def _packets(data, indices, device):
    return base._tensor_packets(data, indices, device)


def _spec(data, indices, device, *, noise=False):
    packets = _packets(data, indices, device)
    return base.author_spectrogram(base._author_noise(packets) if noise else packets)


def _sdg_spec(data, indices, device):
    """Apply the author's single sampled IQ augmentation before the common CIS."""
    from util import augmentation
    from experiments.practical_full_2x2.author_imports import compatible_sdg_author
    compatible_sdg_author(augmentation)
    packets = np.asarray(data[indices]).copy()
    augmented = []
    for packet in packets:
        iq = np.stack((packet.real, packet.imag)).astype(np.float32, copy=False)
        op = augmentation.augmentations[np.random.randint(len(augmentation.augmentations))]
        view = np.asarray(op(iq.copy()), dtype=np.float32)
        if view.shape != (2, 8192) or not np.isfinite(view).all():
            raise ValueError('Invalid SDG source IQ augmentation')
        augmented.append(view[0] + 1j * view[1])
    stacked = np.stack(augmented).astype(np.complex64, copy=False)
    return base.author_spectrogram(base._tensor_packets(stacked, slice(None), device))


def _source(config):
    base.validate_train_config(config)
    data = base._source(config['source_root'])
    cache = Path(config['satellite_root'])
    meta = base._read(cache / 'satellite_source.json')
    if (meta['status'] != 'SOURCE_READY' or meta['role'] != 'L_s' or meta['draws'] != 2
            or meta['seed'] != 2026112548 or meta['target_reads'] or meta['U_truth_reads']):
        raise ValueError('Registered W24 labeled-source cache is required')
    sat = base.load_satellite_cache(cache / 'L_s_satellite_raw.npy', len(data['L_s'][0]))
    return data, sat


def _pseudo(model, method, inputs):
    model.eval()
    with torch.no_grad():
        prob = models.identity(model, method, inputs).softmax(1)
        confidence, labels = prob.max(1)
        mask = confidence >= THRESHOLD
    model.train()
    accepted = int(mask.sum())
    if not accepted:
        return inputs.new_zeros(()), 0
    logits = models.identity(model, method, inputs[mask])
    return F.cross_entropy(logits, labels[mask], reduction='sum') / len(inputs), accepted


def _native_tools(method, config):
    if method == 'ibrff':
        from experiments.practical_full_2x2.author_imports import author_hsic
        return author_hsic(config)
    if method == 'sdg':
        from util.con_losses import SupConLoss
        return SupConLoss()
    return None


def _optimizers(model, method, lr):
    if method == 'riei':
        return (torch.optim.Adam(list(model.ec.parameters()) + list(model.rc.parameters()), lr=lr),
                torch.optim.Adam(model.fed.parameters(), lr=lr))
    if method == 'resnet18':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4), None
    return torch.optim.Adam(model.parameters(), lr=lr), None


def _step(model, method, clean, augmented, satellite, labels, receivers, unlabeled,
          optimizer, encoder_optimizer, stage, tool):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if encoder_optimizer is not None:
        encoder_optimizer.zero_grad(set_to_none=True)
    x = models.input_for(method, clean)
    if method == 'riei':
        output = model(x)
        native = F.cross_entropy(output['emitter_logits'], labels) + F.cross_entropy(output['receiver_logits'], receivers)
    elif method == 'drift':
        from baselines.drift.losses import compute_drift_loss
        native = compute_drift_loss(model(x), labels, receivers, lambda_grl=1., lambda_center=.01,
                    lambda_mse=.02, normalize_features_for_mse=True, center_mode='batch')['loss']
    elif method == 'ibrff':
        tokens, logits = model(x)
        native = F.cross_entropy(logits, labels)
        if stage == 2:
            native = native + .04 * tool(tokens.flatten(1), x.flatten(1))
    elif method == 'sdg':
        inputs = models.input_for(method, torch.cat((clean, augmented)))
        features, logits = model(inputs)
        n = len(labels)
        native = (F.cross_entropy(logits[n:], labels)
                  + tool(features.unsqueeze(1), labels.repeat(2), adv=False)
                  + 100. * tool(features.unsqueeze(1), torch.arange(2, device=labels.device)
                                .repeat_interleave(n), adv=True))
    else:
        native = F.cross_entropy(models.identity(model, method, clean), labels)
    sat = .5 * F.cross_entropy(models.identity(model, method, satellite), labels, label_smoothing=.01)
    pl, accepted = (_pseudo(model, method, unlabeled) if unlabeled is not None
                    else (native.new_zeros(()), 0))
    loss = native + sat + pl
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite comparison objective')
    loss.backward()
    optimizer.step()
    if encoder_optimizer is not None:
        encoder_optimizer.step()
        from baselines.riei_fd.losses import entropy_from_logits, mutual_independence_loss
        heads = tuple(model.ec.parameters()) + tuple(model.rc.parameters())
        for parameter in heads:
            parameter.requires_grad_(False)
        try:
            encoder_optimizer.zero_grad(set_to_none=True)
            output = model(x)
            mi = mutual_independence_loss(output['z_e'], output['z_r'], mode='cosine_abs', reduction='mean')
            entropy = (entropy_from_logits(output['cross_emitter_logits'])
                       + entropy_from_logits(output['cross_receiver_logits']))
            extra = 1.2 * mi - 1.2 * entropy
            if not torch.isfinite(extra):
                raise FloatingPointError('Nonfinite RIEI alternating objective')
            extra.backward()
            encoder_optimizer.step()
        finally:
            for parameter in heads:
                parameter.requires_grad_(True)
    return float(loss.detach()), accepted


@torch.no_grad()
def validate(model, method, rows, indices, device, batch=16):
    model.eval()
    x, y, _ = rows
    total_loss = correct = 0
    for start in range(0, len(indices), batch):
        ids = indices[start:start + batch]
        q = models.identity(model, method, _spec(x, ids, device))
        labels = base._tensor_labels(y[ids], device)
        if q.shape != (len(ids), 10) or not torch.isfinite(q).all():
            raise FloatingPointError('Nonfinite or malformed source validation logits')
        correct += int((q.argmax(1) == labels).sum())
        total_loss += float(F.cross_entropy(q, labels, reduction='sum'))
    return dict(n=len(indices), correct=correct, accuracy=correct / len(indices), nll=total_loss / len(indices))


def _save(path, model, config, stage, epoch, val, seen, accepted):
    torch.save(dict(state_dict=model.state_dict(), method=config['method'], seed=config['seed'],
               stage=stage, epoch=epoch, validation=val, U_seen=seen, U_accepted=accepted,
               target_reads=0, U_truth_reads=0), path)


def train(config, device='cuda:0'):
    base._numerics()
    method, seed = config['method'], config['seed']
    if method == 'star_b':
        return train_star(config, device)
    epochs, batch, lr, stages = BUDGETS[method]
    data, satellite = _source(config)
    x, y, rx = data['L_s']
    u = data['U_s'][0]
    valid = data['V']
    sample_v = base._subset(valid[1], valid[2])
    all_v = np.arange(len(valid[0]))
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    root = Path(config['run_root']) / 'F' / f'{method}-{seed}'
    root.mkdir(parents=True, exist_ok=False)
    base._write(root / 'resolved_config.json', dict(config, epochs_per_stage=epochs, stages=stages,
                batch_size=batch, lr=lr, representation='CIS 52x126, reshape 2x3276',
                pl_threshold=THRESHOLD, pl_last_epochs=16, satellite_weight=.5,
                satellite_label_smoothing=.01, initialization='scratch'))
    model = models.build(method, config).to(device)
    tool = _native_tools(method, config)
    if method == 'sdg':
        tool = tool.to(device)
    start_time = time.monotonic()
    trained_seen = trained_accepted = 0
    trajectory_seen = trajectory_accepted = 0
    for stage in range(1, stages + 1):
        if stage > 1:
            parent = base._load(root / f'stage{stage-1}.pt', device)
            model.load_state_dict(parent['state_dict'], strict=True)
            trajectory_seen, trajectory_accepted = parent['U_seen'], parent['U_accepted']
        opt, encoder_opt = _optimizers(model, method, lr)
        scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=.1,
                     patience=5, min_lr=1e-6) if method == 'ibrff' else None)
        cosine = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(x) / batch),
                  eta_min=1e-6) if method == 'resnet18' else None)
        best = None
        with (root / f'epochs-stage{stage}.jsonl').open('x', encoding='utf-8') as log:
            for epoch in range(1, epochs + 1):
                order = rng.permutation(len(x))
                losses = []
                epoch_seen = epoch_accepted = 0
                for start in range(0, len(order), batch):
                    ids = order[start:start + batch]
                    if len(ids) < 2:
                        continue
                    clean = _spec(x, ids, device, noise=method != 'sdg')
                    aug = _sdg_spec(x, ids, device) if method == 'sdg' else None
                    sat = _spec(satellite[(epoch - 1) % 2], ids, device)
                    labels = base._tensor_labels(y[ids], device)
                    receivers = base._tensor_labels(rx[ids], device)
                    ui = rng.choice(len(u), size=len(ids), replace=False)
                    unspec = _spec(u, ui, device, noise=True) if epoch > epochs - 16 else None
                    loss, accepted = _step(model, method, clean, aug, sat, labels, receivers,
                                           unspec, opt, encoder_opt, stage, tool)
                    if cosine is not None:
                        cosine.step()
                    losses.append(loss)
                    if unspec is not None:
                        epoch_seen += len(ui)
                        epoch_accepted += accepted
                trained_seen += epoch_seen
                trained_accepted += epoch_accepted
                trajectory_seen += epoch_seen
                trajectory_accepted += epoch_accepted
                sample = validate(model, method, valid, sample_v, device)
                if scheduler and epoch >= 25:
                    scheduler.step(sample['nll'])
                full = validate(model, method, valid, all_v, device) if epoch > epochs - VALIDATE_FINAL else None
                if full is not None:
                    ranking = (-full['nll'],) if stage < stages else (full['correct'], -full['nll'])
                    if best is None or ranking > best:
                        _save(root / f'stage{stage}.pt', model, config, stage, epoch, full,
                              trajectory_seen, trajectory_accepted)
                        best = ranking
                entry = dict(stage=stage, epoch=epoch, loss=float(np.mean(losses)), validation_1200=sample,
                             validation_full=full, U_seen=epoch_seen, U_accepted=epoch_accepted,
                             lr=opt.param_groups[0]['lr'])
                log.write(json.dumps(entry, allow_nan=False) + '\n')
                log.flush()
                print('CIS_EPOCH', method, seed, stage, epoch, sample['correct'],
                      'PL', epoch_accepted, '/', epoch_seen, flush=True)
    chosen = base._load(root / f'stage{stages}.pt', 'cpu')
    base._write(root / 'complete.json', dict(status='SOURCE_FROZEN', method=method, seed=seed,
                checkpoint=f'stage{stages}.pt', epoch=chosen['epoch'], validation=chosen['validation'],
                selected_U_seen=chosen['U_seen'], selected_U_accepted=chosen['U_accepted'],
                training_U_seen=trained_seen, training_U_accepted=trained_accepted, target_reads=0, U_truth_reads=0,
                seconds=time.monotonic() - start_time, peak_gpu_bytes=torch.cuda.max_memory_allocated()))


@torch.no_grad()
def _star_reestimate(model, clean, satellite, device):
    from experiments.star_pamf_practical.view_bn import ViewBatchNorm, view_context
    model.eval()
    banks = [layer for layer in model.encoder.modules() if isinstance(layer, ViewBatchNorm)]
    order = np.random.default_rng(92001).permutation(len(clean))
    for bank, packets in (('clean', clean), ('sg', satellite)):
        with view_context(model.encoder, bank):
            for layer in banks:
                layer.reset_bank()
                layer.momentum = None
                layer.train()
            for start in range(0, len(clean), 16):
                ids = order[start:start + 16]
                model.encoder(models.channels(_spec(packets, ids, device)))
    for layer in banks:
        layer.momentum = .1
    model.eval()


@torch.no_grad()
def _star_calibrate(model, validation, device):
    from experiments.star_pamf_practical.temperature import fit_temperature
    x, y, _ = validation
    logits = []
    model.eval()
    for start in range(0, len(x), 16):
        ids = slice(start, min(start + 16, len(x)))
        logits.append(models.identity(model, 'star_b', _spec(x, ids, device)).cpu())
    return fit_temperature(torch.cat(logits), torch.tensor(y.tolist(), dtype=torch.long))


def _star_view(clean, satellite, probability, rng):
    active = torch.tensor((rng.random(len(clean)) < probability).tolist(), device=clean.device)
    return torch.where(active[:, None, None, None], satellite, clean), int(active.sum())


def _star_sampler(y, rx, seed):
    from experiments.star_pamf_practical.schedule import StratifiedCycleSampler
    strata = torch.tensor(np.column_stack((y, rx, rx)).tolist(), dtype=torch.long)
    return StratifiedCycleSampler(strata, seed)


def train_star(config, device):
    from copy import deepcopy
    from experiments.practical_full_2x2.cache import probability
    from experiments.star_pamf_practical import training as star
    from experiments.star_pamf_practical.model import Domain_Classifier
    from experiments.star_pamf_practical.schedule import smooth_lr_factor, update_inference_ema

    data, satellite = _source(config)
    u_root = Path(config['run_root'])
    u_meta = base._read(u_root / 'star_u_satellite_source.json')
    if (u_meta['role'] != 'U_s' or u_meta['status'] != 'SOURCE_READY'
            or u_meta['target_reads'] or u_meta['U_truth_reads']):
        raise ValueError('STAR B requires its source-U-only paired satellite cache')
    x, y, rx = data['L_s']
    u, _, urx = data['U_s']
    u_sat = np.load(u_root / 'U_s_satellite_raw.npy', mmap_mode='r', allow_pickle=False)
    if u_sat.shape != (len(u), 8192) or u_sat.dtype != np.complex64:
        raise ValueError('Wrong STAR B U satellite cache shape')
    cfg = replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                  label_batch=16, unlabeled_batch=32)
    seed = config['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    root = Path(config['run_root']) / 'F' / f'star_b-{seed}'
    root.mkdir(parents=True, exist_ok=False)
    base._write(root / 'resolved_config.json', dict(config, recipe=asdict(cfg), initialization='scratch',
                representation='CIS 52x126, reshape 2x3276', source_L_satellite='W24 two native draws',
                source_U_satellite='one W24-family native draw; hidden U TX',
                adaptation='batch sizes reduced for CIS; original B losses and schedules retained'))
    model = models.build('star_b', config).to(device)
    discriminator = Domain_Classifier(5).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_model)
    domain_opt = torch.optim.Adam(discriminator.parameters(), lr=cfg.lr_domain)
    sampler = _star_sampler(y, rx, cfg.smooth_batch_seed)
    teacher = average = None
    temperature = 1.
    seen = accepted_total = 0
    start_time = time.monotonic()
    with (root / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            sampler.set_epoch(epoch)
            labeled = np.asarray(list(sampler))
            unlabeled = np.random.default_rng(cfg.smooth_batch_seed + epoch).permutation(len(u))
            rng = np.random.default_rng(cfg.practical_application_seed + epoch)
            p = probability((epoch - 1) / cfg.epochs)
            factor = smooth_lr_factor(epoch, cfg)
            opt.param_groups[0]['lr'] = cfg.lr_model * factor
            domain_opt.param_groups[0]['lr'] = cfg.lr_domain * factor
            epoch_seen = epoch_accepted = active_l = active_u = 0
            losses = []
            for step, start in enumerate(range(0, len(labeled), cfg.label_batch)):
                li = labeled[start:start + cfg.label_batch]
                ui = unlabeled[step * cfg.unlabeled_batch:(step + 1) * cfg.unlabeled_batch]
                if len(ui) != cfg.unlabeled_batch or len(li) < 2:
                    raise ValueError('STAR B fixed batches require enough source samples')
                lx = _spec(x, li, device)
                ls, lc = _star_view(lx, _spec(satellite[(epoch - 1) % 2], li, device), p, rng)
                ux = _spec(u, ui, device)
                us, uc = _star_view(ux, _spec(u_sat, ui, device), p, rng)
                opt.zero_grad(set_to_none=True)
                domain_opt.zero_grad(set_to_none=True)
                loss, accepted = star.objective(model, discriminator,
                    (lx, ls, base._tensor_labels(y[li], device)),
                    (ux, us, base._tensor_labels(urx[ui], device)), teacher, temperature, epoch, cfg,
                    labeled_receivers=base._tensor_labels(rx[li], device))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite STAR B loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                opt.step()
                domain_opt.step()
                if epoch >= cfg.average_from:
                    average = update_inference_ema(average, model, cfg.average_decay)
                epoch_seen += len(ui)
                epoch_accepted += int(accepted)
                active_l += lc
                active_u += uc
                losses.append(float(loss.detach()))
            seen += epoch_seen
            accepted_total += epoch_accepted
            if epoch == cfg.frozen_teacher_epoch:
                teacher = deepcopy(model).eval().requires_grad_(False)
                _star_reestimate(teacher, x, satellite[0], device)
                temperature, calibration = _star_calibrate(teacher, data['V'], device)
                base._write(root / 'source_teacher_calibration.json', calibration)
            entry = dict(epoch=epoch, loss=float(np.mean(losses)), U_seen=epoch_seen,
                         U_accepted=epoch_accepted, L_satellite_active=active_l,
                         U_satellite_active=active_u, probability=p, lr=opt.param_groups[0]['lr'])
            log.write(json.dumps(entry, allow_nan=False) + '\n')
            log.flush()
            print('CIS_STAR_EPOCH', seed, epoch, 'PL', epoch_accepted, '/', epoch_seen, flush=True)
    if average is None:
        raise RuntimeError('Missing STAR B E76-E100 EMA')
    _star_reestimate(average, x, satellite[0], device)
    validation = validate(average, 'star_b', data['V'], np.arange(len(data['V'][0])), device)
    _save(root / 'stage1.pt', average, config, 1, cfg.epochs, validation, seen, accepted_total)
    base._write(root / 'complete.json', dict(status='SOURCE_FROZEN', method='star_b', seed=seed,
                checkpoint='stage1.pt', epoch=cfg.epochs, validation=validation,
                selected_U_seen=seen, selected_U_accepted=accepted_total,
                training_U_seen=seen, training_U_accepted=accepted_total, target_reads=0, U_truth_reads=0,
                seconds=time.monotonic() - start_time, peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def smoke(config, device='cpu'):
    """One real L/U source step and checkpoint reload for every candidate."""
    from copy import deepcopy
    from experiments.star_pamf_practical import training as star
    from experiments.star_pamf_practical.model import Domain_Classifier

    base._numerics()
    data, satellite = _source(config)
    ids = np.arange(4)
    x, y, rx = data['L_s']
    ux = _spec(data['U_s'][0], ids, device)
    clean = _spec(x, ids, device)
    sat = _spec(satellite[0], ids, device)
    labels = base._tensor_labels(y[ids], device)
    receivers = base._tensor_labels(rx[ids], device)
    root = Path(config['run_root']) / 'smoke'
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    for method in models.METHODS:
        torch.manual_seed(base.PILOT)
        model = models.build(method, config).to(device)
        if method == 'star_b':
            cfg = replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                          label_batch=4, unlabeled_batch=4)
            discriminator = Domain_Classifier(5).to(device)
            opt = torch.optim.Adam(list(model.parameters()) + list(discriminator.parameters()), lr=.001)
            # Initialize the LazyLinear before cloning the source-only teacher.
            models.identity(model, method, clean)
            teacher = deepcopy(model).eval().requires_grad_(False)
            _star_reestimate(teacher, x[:4], satellite[0, :4], device)
            v_x, v_y, v_rx = data['V']
            temperature, calibration = _star_calibrate(teacher, (v_x[:4], v_y[:4], v_rx[:4]), device)
            ls, _ = _star_view(clean, sat, .5, np.random.default_rng(base.PILOT))
            sampler = _star_sampler(y[:4], rx[:4], cfg.smooth_batch_seed)
            if len(list(sampler)) != 4 or calibration['samples'] != 4:
                raise ValueError('STAR source sampler or calibration smoke failed')
            loss, selected = star.objective(model, discriminator, (clean, ls, labels),
                (ux, ux, base._tensor_labels(data['U_s'][2][ids], device)), teacher, temperature, 6, cfg,
                labeled_receivers=receivers)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('STAR source smoke loss is nonfinite')
            loss.backward()
            opt.step()
        else:
            tool = _native_tools(method, config)
            if method == 'sdg':
                tool = tool.to(device)
            optimizer, encoder = _optimizers(model, method, BUDGETS[method][2])
            augmented = _sdg_spec(x, ids, device) if method == 'sdg' else None
            loss, selected = _step(model, method, clean, augmented, sat, labels, receivers,
                                   ux, optimizer, encoder, BUDGETS[method][3], tool)
        path = root / f'{method}.pt'
        torch.save(dict(state_dict=model.state_dict(), target_reads=0, U_truth_reads=0), path)
        saved = base._load(path, device)
        restored = models.build(method, config).to(device).eval()
        restored.load_state_dict(saved['state_dict'], strict=True)
        with torch.no_grad():
            logits = models.identity(restored, method, clean)
        if logits.shape != (4, 10) or not torch.isfinite(logits).all():
            raise ValueError(f'{method} source checkpoint reload failed')
        results[method] = dict(logits=list(logits.shape), accepted=int(selected), loss=float(loss))
        print('CIS_SOURCE_CHECKPOINT_SMOKE_PASS', method, results[method], flush=True)
    base._write(root / 'complete.json', dict(status='PASS', methods=results,
                target_reads=0, U_truth_reads=0))


@torch.no_grad()
def predict(config):
    from .data import TARGET
    from .full_packet_data import LIMIT
    from .full_packet_views import native, target_contract

    base._numerics()
    target = Path(config['target_root'])
    target_contract(target)
    method, seed = config['method'], config['seed']
    row = f'{method}-{seed}'
    root = Path(config['run_root'])
    folder = root / 'F' / row
    record = base._read(folder / 'complete.json')
    saved = base._load(folder / record['checkpoint'], 'cpu')
    if (record['status'] != 'SOURCE_FROZEN' or record['method'] != method or record['seed'] != seed
            or saved['method'] != method or saved['seed'] != seed or saved['epoch'] != record['epoch']
            or saved['target_reads'] or saved['U_truth_reads']):
        raise ValueError('Prediction requires the same row source-frozen checkpoint')
    model = models.build(method, config).cuda().eval()
    model.load_state_dict(saved['state_dict'], strict=True)
    out = root / 'predictions' / row
    out.mkdir(parents=True, exist_ok=False)
    for receiver in TARGET:
        packets = native(target, receiver, LIMIT)
        predicted = []
        for start in range(0, LIMIT, 16):
            ids = slice(start, min(start + 16, LIMIT))
            logits = models.identity(model, method, _spec(packets, ids, 'cuda:0'))
            if logits.shape != (len(packets[ids]), 10) or not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite target prediction')
            predicted.append(np.asarray(logits.argmax(1).cpu().tolist(), dtype=np.int16))
        np.save(out / f'{receiver}__clean__direct.npy', np.concatenate(predicted), allow_pickle=False)
        print('CIS_BLIND_PREDICTION', row, receiver, LIMIT, flush=True)
    base._write(out / 'complete.json', dict(status='PREDICTIONS_FROZEN', seed=seed, variant=method,
                views=['clean'], receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False))
