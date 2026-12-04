"""Receiver-agnostic LoRa author architecture with ordinary source-U PL.

The architecture and channel-independent spectrogram follow Shen et al.,
https://github.com/gxhen/receiverAgnosticRFFI.  This PyTorch implementation
uses the project LoRa data roles and a separately registered PL schedule.
"""
import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def author_spectrogram(iq):
    """Reproduce the author's 128-point boxcar adjacent-frame spectral ratio."""
    if not torch.is_complex(iq) or iq.ndim != 2 or iq.shape[1] != 8192:
        raise ValueError('Expected a batch of 8192-point complex LoRa packets')
    power = iq.abs().square().mean(dim=1, keepdim=True)
    if not torch.isfinite(power).all() or (power <= 0).any():
        raise ValueError('LoRa packets must have finite, nonzero energy')
    normalized = iq / power.sqrt()
    windows = normalized.unfold(-1, 128, 64)
    spectrum = torch.fft.fftshift(torch.fft.fft(windows, dim=-1) / 128, dim=-1)
    spectrum = spectrum.transpose(1, 2) + 1e-12
    ratio = spectrum[:, :, 1:] / spectrum[:, :, :-1]
    return torch.log10(ratio.abs().square())[:, None, 38:90, :].float()


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


def gradient_reverse(x):
    return _Reverse.apply(x)


def pseudo_label_loss(teacher_logits, student_logits, threshold=0.95):
    with torch.no_grad():
        confidence, labels = teacher_logits.softmax(dim=1).max(dim=1)
        accepted = confidence >= threshold
    count = int(accepted.sum().item())
    if not count:
        return student_logits.sum() * 0, 0
    loss = F.cross_entropy(student_logits[accepted], labels[accepted], reduction='sum')
    return loss / len(student_logits), count


def validate_train_config(config):
    if any('target' in str(key).lower() or 'query' in str(key).lower() for key in config):
        raise ValueError('A training worker must not receive target or query handles')


def validate_metadata(role, metadata):
    if role == 'U_s' and any(key in metadata for key in ('y', 'label', 'labels', 'tx')):
        raise ValueError('Unlabeled source metadata exposes transmitter truth')
    if role not in ('L_s', 'U_s', 'V'):
        raise ValueError('Unexpected source role')
    if 'rx_i' not in metadata or (role != 'U_s' and 'y' not in metadata):
        raise ValueError('Incomplete source metadata')


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.shortcut = nn.Conv2d(in_channels, channels, 1) if in_channels != channels else nn.Identity()

    def forward(self, x):
        return F.relu(self.conv2(F.relu(self.conv1(x))) + self.shortcut(x))


class AuthorRA(nn.Module):
    """Nine-convolution feature extractor and the author's two 128-unit heads."""
    def __init__(self, n_tx=10, n_rx=5):
        super().__init__()
        self.stem = nn.Conv2d(1, 32, 7, stride=2)
        self.blocks = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32),
                                    ResidualBlock(32, 64), ResidualBlock(64, 64))
        self.feature = nn.Linear(13 * 31 * 64, 512)
        self.tx_hidden, self.tx_output = nn.Linear(512, 128), nn.Linear(128, n_tx)
        self.rx_hidden, self.rx_output = nn.Linear(512, 128), nn.Linear(128, n_rx)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, spec, return_rx=True):
        if spec.ndim != 4 or tuple(spec.shape[1:]) != (1, 52, 126):
            raise ValueError('Author network expects 52 x 126 channel-independent spectrograms')
        x = F.relu(self.stem(F.pad(spec, (2, 3, 2, 3))))
        x = F.avg_pool2d(self.blocks(x), 2)
        x = x.permute(0, 2, 3, 1).contiguous().flatten(1)
        z = F.normalize(self.feature(x), dim=1, eps=1e-12)
        tx = self.tx_output(F.relu(self.tx_hidden(z)))
        if not return_rx:
            return tx
        rx = self.rx_output(F.relu(self.rx_hidden(gradient_reverse(z))))
        return tx, rx


RUN = '20261204-phase1-lora-authorra-pl-m3-r03'
PILOT = 2026092702
EPOCHS = 112
STEPS = 88
PL_THRESHOLD = 0.95
PILOT_SOURCE_ACCURACY = 0.20
VARIANTS = ('pl', 'sup')


def use_pl(epoch, variant):
    if epoch < 1 or epoch > EPOCHS:
        raise ValueError('Epoch is outside the registered training schedule')
    if variant not in ('pl', 'sup'):
        raise ValueError('Unknown author method variant')
    return variant == 'pl' and epoch > 96


def next_seeds(pilot_accuracy):
    return (2026092701, 2026092703) if pilot_accuracy >= PILOT_SOURCE_ACCURACY else ()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value, *, update=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if update else 'x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def _source(root):
    from .full_packet_views import native, source_contract

    root = Path(root)
    contract = source_contract(root)
    rows = {}
    for role in ('L_s', 'U_s', 'V'):
        with np.load(root / f'{role}_metadata.npz', allow_pickle=False) as metadata:
            validate_metadata(role, metadata)
            y = None if role == 'U_s' else metadata['y'].astype(np.int64)
            rx = metadata['rx_i'].astype(np.int64)
        x = native(root, role, contract['counts'][role])
        if len(rx) != len(x) or (y is not None and len(y) != len(x)):
            raise ValueError(f'Incorrect {role} source role length')
        rows[role] = x, y, rx
    return rows


def _subset(y, rx):
    rng = np.random.default_rng(392005)
    groups = [np.flatnonzero((y == tx) & (rx == receiver))
              for receiver in range(5) for tx in range(10)]
    if any(len(group) < 24 for group in groups):
        raise ValueError('Source validation lacks a stratified TX/RX group')
    return np.concatenate([rng.choice(group, 24, replace=False) for group in groups])


def _tensor_packets(packets, indices, device):
    data = np.asarray(packets[indices]).copy()
    return torch.frombuffer(data, dtype=torch.complex64).reshape(data.shape).to(device)


def _tensor_labels(labels, device):
    return torch.tensor([int(value) for value in labels], dtype=torch.long, device=device)


def load_satellite_cache(path, labeled_count):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.shape != (2, labeled_count, 8192) or data.dtype != np.complex64:
        raise ValueError('The labeled satellite cache must contain two aligned native packet draws')
    return data


def satellite_classification_loss(model, iq, labels):
    return 0.5 * F.cross_entropy(model(author_spectrogram(iq), return_rx=False), labels,
                                 label_smoothing=0.01)


def _author_noise(packets):
    """The author's per-packet uniform 0--49 dB AWGN augmentation."""
    snr = torch.rand(len(packets), device=packets.device) * 49.0
    power = packets.abs().square().mean(dim=1)
    scale = (power / (2 * torch.pow(10.0, snr / 10))).sqrt()[:, None]
    noise = torch.complex(torch.randn_like(packets.real), torch.randn_like(packets.real))
    return packets + noise * scale


@torch.no_grad()
def _validate(model, rows, indices, device):
    x, y, rx = rows
    model.eval()
    correct = total = 0
    tx_loss = rx_loss = 0.0
    for start in range(0, len(indices), 64):
        ids = indices[start:start + 64]
        tx_label = _tensor_labels(y[ids], device)
        rx_label = _tensor_labels(rx[ids], device)
        tx, receiver = model(author_spectrogram(_tensor_packets(x, ids, device)))
        if not torch.isfinite(tx).all() or not torch.isfinite(receiver).all():
            raise FloatingPointError('Nonfinite source validation logits')
        tx_loss += float(F.cross_entropy(tx, tx_label, reduction='sum').item())
        rx_loss += float(F.cross_entropy(receiver, rx_label, reduction='sum').item())
        correct += int((tx.argmax(1) == tx_label).sum().item())
        total += len(ids)
    return dict(n=total, correct=correct, accuracy=correct / total,
                nll=tx_loss / total, rx_nll=rx_loss / total)


def _numerics():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _load(path, device):
    from inspect import signature
    options = {'weights_only': True} if 'weights_only' in signature(torch.load).parameters else {}
    return torch.load(path, map_location=device, **options)


def smoke(config):
    validate_train_config(config)
    _numerics()
    rows = _source(config['source_root'])
    torch.manual_seed(PILOT)
    model = AuthorRA()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    labeled, y, rx = rows['L_s']
    source_u = rows['U_s'][0]
    tx, receiver = model(author_spectrogram(_tensor_packets(labeled, [0, 1], 'cpu')))
    loss = F.cross_entropy(tx, _tensor_labels(y[:2], 'cpu')) + F.cross_entropy(receiver, _tensor_labels(rx[:2], 'cpu'))
    with torch.no_grad():
        teacher = model(author_spectrogram(_tensor_packets(source_u, [0, 1], 'cpu')), return_rx=False)
    student = model(author_spectrogram(_tensor_packets(source_u, [0, 1], 'cpu')), return_rx=False)
    pl, accepted = pseudo_label_loss(teacher, student, PL_THRESHOLD)
    total = loss + pl
    if not torch.isfinite(total):
        raise FloatingPointError('Source-only training smoke produced nonfinite loss')
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    optimizer.step()
    path = Path(config['run_root']) / 'smoke_checkpoint.pt'
    torch.save({'state_dict': model.state_dict(), 'target_reads': 0, 'U_truth_reads': 0}, path)
    restored = AuthorRA()
    saved = _load(path, 'cpu')
    restored.load_state_dict(saved['state_dict'], strict=True)
    restored.eval()
    with torch.no_grad():
        q = restored(author_spectrogram(_tensor_packets(labeled, [0, 1], 'cpu')), return_rx=False)
    if q.shape != (2, 10) or not torch.isfinite(q).all():
        raise ValueError('Real-source checkpoint reload failed')
    print('SOURCE_SMOKE_PASS', 'L=2', 'U=2', 'accepted=', accepted, 'target_reads=0', flush=True)


def train(config, *, satellite_path=None):
    validate_train_config(config)
    _numerics()
    device = torch.device('cuda:0')
    seed = config['seed']
    variant = config['variant']
    use_pl(1, variant)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    source = _source(config['source_root'])
    x_l, y_l, rx_l = source['L_s']
    x_u = source['U_s'][0]
    satellite = load_satellite_cache(satellite_path, len(x_l)) if satellite_path is not None else None
    valid = source['V']
    sample_v = _subset(valid[1], valid[2])
    all_v = np.arange(len(valid[0]))
    root = Path(config['run_root']) / 'F' / f'{variant}-{seed}'
    root.mkdir(parents=True, exist_ok=False)
    resolved = dict(config, plain_pl_threshold=PL_THRESHOLD,
                    satellite_source_role='L_s' if satellite is not None else None,
                    satellite_cache=str(satellite_path) if satellite is not None else None,
                    satellite_ce_weight=0.5 if satellite is not None else 0.0,
                    satellite_label_smoothing=0.01 if satellite is not None else None)
    _write(root / 'resolved_config.json', resolved)
    model = AuthorRA().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=10)
    best = None
    seen_u = accepted_u = 0
    started = time.monotonic()
    with (root / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            sums = np.zeros(4, dtype=np.float64)
            seen_epoch = accepted_epoch = 0
            for _ in range(STEPS):
                idx = rng.choice(len(x_l), 64, replace=False)
                iq = _author_noise(_tensor_packets(x_l, idx, device))
                tx, receiver = model(author_spectrogram(iq))
                tx_loss = F.cross_entropy(tx, _tensor_labels(y_l[idx], device))
                rx_loss = F.cross_entropy(receiver, _tensor_labels(rx_l[idx], device))
                sat_loss = tx_loss.new_zeros(())
                if satellite is not None:
                    sat_iq = _tensor_packets(satellite[(epoch - 1) % 2], idx, device)
                    sat_loss = satellite_classification_loss(model, sat_iq, _tensor_labels(y_l[idx], device))
                pl = tx_loss.new_zeros(())
                if use_pl(epoch, variant):
                    idx_u = rng.choice(len(x_u), 16, replace=False)
                    spec_u = author_spectrogram(_author_noise(_tensor_packets(x_u, idx_u, device)))
                    model.eval()
                    with torch.no_grad():
                        teacher = model(spec_u, return_rx=False)
                    model.train()
                    student = model(spec_u, return_rx=False)
                    pl, accepted = pseudo_label_loss(teacher, student, PL_THRESHOLD)
                    accepted_epoch += accepted
                    seen_epoch += len(idx_u)
                loss = tx_loss + rx_loss + pl + sat_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite author-method training loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                sums += [tx_loss.item(), rx_loss.item(), pl.item(), sat_loss.item()]
            accepted_u += accepted_epoch
            seen_u += seen_epoch
            val = _validate(model, valid, sample_v, device)
            scheduler.step(val['nll'] + val['rx_nll'])
            full = None
            if epoch in (100, 104, 108, 112):
                full = _validate(model, valid, all_v, device)
                ranking = (full['correct'], -full['nll'])
                if best is None or ranking > best:
                    torch.save(dict(state_dict=model.state_dict(), seed=seed, variant=variant,
                                    epoch=epoch, validation=full,
                                    U_seen=seen_u, U_accepted=accepted_u,
                                    satellite_batches=epoch * STEPS if satellite is not None else 0,
                                    target_reads=0, U_truth_reads=0), root / 'best.pt')
                    best = ranking
            entry = dict(epoch=epoch, steps=STEPS, L_tx=float(sums[0] / STEPS),
                         L_rx=float(sums[1] / STEPS), U_pl=float(sums[2] / STEPS),
                         satellite_weighted_ce=float(sums[3] / STEPS),
                         satellite_batches=STEPS if satellite is not None else 0,
                         U_seen=seen_epoch, U_accepted=accepted_epoch, validation_1200=val,
                         validation_full=full, lr=optimizer.param_groups[0]['lr'])
            log.write(json.dumps(entry, allow_nan=False) + '\n')
            log.flush()
            print('RA_AUTHOR_EPOCH', seed, epoch, 'V1200', val['correct'],
                  'U', accepted_epoch, '/', seen_epoch, 'LR', optimizer.param_groups[0]['lr'], flush=True)
    checkpoint = _load(root / 'best.pt', 'cpu')
    _write(root / 'complete.json', dict(status='SOURCE_FROZEN', seed=seed, variant=variant,
           epoch=checkpoint['epoch'],
           validation=checkpoint['validation'], selected_U_seen=checkpoint['U_seen'],
           selected_U_accepted=checkpoint['U_accepted'], training_U_seen=seen_u,
           training_U_accepted=accepted_u,
           selected_satellite_batches=checkpoint['satellite_batches'],
           training_satellite_batches=EPOCHS * STEPS if satellite is not None else 0,
           target_reads=0, U_truth_reads=0, seconds=time.monotonic() - started,
           peak_gpu_bytes=torch.cuda.max_memory_allocated()))


@torch.no_grad()
def predict(config):
    from .data import TARGET
    from .full_packet_data import LIMIT
    from .full_packet_views import native, target_contract

    _numerics()
    target = Path(config['target_root'])
    target_contract(target)
    root = Path(config['run_root'])
    seed = config['seed']
    variant = config['variant']
    use_pl(1, variant)
    row = f'{variant}-{seed}'
    saved = _load(root / 'F' / row / 'best.pt', 'cpu')
    record = _read(root / 'F' / row / 'complete.json')
    if (record['status'] != 'SOURCE_FROZEN' or saved['seed'] != seed or saved['epoch'] != record['epoch']
            or saved['variant'] != variant or record['variant'] != variant
            or saved['target_reads'] != 0 or saved['U_truth_reads'] != 0):
        raise ValueError('Prediction requires its own source-frozen classifier')
    model = AuthorRA().cuda().eval()
    model.load_state_dict(saved['state_dict'], strict=True)
    out = root / 'predictions' / row
    out.mkdir(parents=True, exist_ok=False)
    for receiver in TARGET:
        x = native(target, receiver, LIMIT)
        predicted = []
        for start in range(0, LIMIT, 64):
            ids = slice(start, min(start + 64, LIMIT))
            q = model(author_spectrogram(_tensor_packets(x, ids, 'cuda:0')), return_rx=False)
            if not torch.isfinite(q).all():
                raise FloatingPointError('Nonfinite blind target prediction')
            predicted.append(np.asarray(q.argmax(1).cpu().tolist(), dtype=np.int16))
        np.save(out / f'{receiver}__clean__direct.npy', np.concatenate(predicted), allow_pickle=False)
        print('RA_AUTHOR_BLIND_PREDICTION', seed, receiver, LIMIT, flush=True)
    _write(out / 'complete.json', dict(status='PREDICTIONS_FROZEN', seed=seed, variant=variant,
           views=['clean'], receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False))


def _job(rt, kind, seed=None, gpu=None, variant=None):
    root = Path(rt['run_root'])
    config = dict(run_id=RUN, run_root=rt['run_root'], source_root=rt['source_root'],
                  code_commit=rt['code_commit'], seed=seed)
    if seed is not None:
        config['variant'] = variant
    if kind == 'predict':
        config['target_root'] = rt['target_root']
    name = f'{kind}-{variant}-{seed}' if seed is not None else kind
    cfg = root / 'configs' / f'{name}.json'
    _write(cfg, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    log = root / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x', encoding='utf-8') as stream:
        child = subprocess.Popen([sys.executable, '-u', '-m', rt['runner'], kind, str(cfg)],
                                 cwd=rt['release_root'], env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT)
    print('RA_AUTHOR_WORKER', kind, seed, child.pid, 'GPU', gpu, flush=True)
    return child


def _wait_gpu(rt, state, pending, completed, seeds):
    from .runner import available
    while True:
        gpus = available(rt['allowed_gpus'], max_compute_processes=rt['max_compute_processes'],
                         min_free_mib=8192)
        if gpus:
            return gpus[0]
        _write(state, dict(status='WAITING_GPU', pending=pending,
                           completed=completed, seeds=seeds), update=True)
        print('RA_AUTHOR_WAITING_GPU', pending, flush=True)
        time.sleep(30)


def _predict_row(rt, state, completed, seeds, seed, variant):
    row = f'{variant}-{seed}'
    gpu = _wait_gpu(rt, state, f'predict-{row}', completed, seeds)
    _write(state, dict(status='PREDICTING', row=row, completed=completed, seeds=seeds), update=True)
    if _job(rt, 'predict', seed, gpu, variant).wait():
        raise RuntimeError(f'Blind prediction failed for {row}')
    completed.append(row)
    _write(state, dict(status='ROW_PREDICTIONS_FROZEN', row=row,
                       completed=completed, seeds=seeds), update=True)


def dispatch(rt):
    root = Path(rt['run_root'])
    if rt['run_id'] != RUN or root.name != RUN or root.parent.name != 'runs':
        raise ValueError('Unexpected run root')
    root.mkdir(parents=True, exist_ok=False)
    state = root / 'state.json'
    seeds, completed = [PILOT], []
    try:
        _write(state, dict(status='SOURCE_SMOKE', completed=[]))
        if _job(rt, 'smoke').wait():
            raise RuntimeError('Real-source checkpoint smoke failed')
        index = 0
        while index < len(seeds):
            seed = seeds[index]
            for variant in VARIANTS:
                row = f'{variant}-{seed}'
                gpu = _wait_gpu(rt, state, f'train-{row}', completed, seeds)
                _write(state, dict(status='SOURCE_TRAINING', row=row, completed=completed, seeds=seeds), update=True)
                if _job(rt, 'train', seed, gpu, variant).wait():
                    raise RuntimeError(f'Source training failed for {row}')
                if seed != PILOT:
                    _predict_row(rt, state, completed, seeds, seed, variant)
            if seed == PILOT:
                validation = {variant: _read(root / 'F' / f'{variant}-{seed}' / 'complete.json')['validation']
                              for variant in VARIANTS}
                extra = next_seeds(min(record['accuracy'] for record in validation.values()))
                seeds.extend(extra)
                _write(root / 'source_decision.json', dict(pilot=seed, validation=validation,
                       threshold=PILOT_SOURCE_ACCURACY, extra_seeds=list(extra), target_reads=0))
                for variant in VARIANTS:
                    _predict_row(rt, state, completed, seeds, seed, variant)
            index += 1
        _write(state, dict(status='PREDICTIONS_FROZEN', completed=completed, seeds=seeds,
                           target_truth_read=False), update=True)
    except Exception as error:
        _write(state, dict(status='FAILED', error=str(error), completed=completed, seeds=seeds), update=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('dispatch', 'smoke', 'train', 'predict'))
    parser.add_argument('runtime', type=Path)
    args = parser.parse_args()
    {'dispatch': dispatch, 'smoke': smoke, 'train': train, 'predict': predict}[args.kind](_read(args.runtime))
