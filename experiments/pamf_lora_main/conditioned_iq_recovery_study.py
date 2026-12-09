"""Independent per-dataset source recovery research with a frozen IQ observer."""

import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import torch

from . import adaptive_iq_frontend as front
from . import adaptive_iq_frontend_confirm as observer
from . import adaptive_iq_frontend_study as study
from . import conditioned_iq_recovery as recovery
from .observation_window_probe import CONFIG, ScaleMatcher, load_bank, panel


DATA_SEED = 2026121091
MODEL_SEED = 2026121092
FIT_EXTRA = {'wisig': 36, 'lora': 108}
TEST_PER_GROUP = {'wisig': 8, 'lora': 24}
CONTROL = ('raw', 'front_only', 'linear_map')


def safe_split(groups, side):
    pre = study.select(groups, side)
    known = np.concatenate((panel(groups, CONFIG[side]['per_group']), observer.new_ids(groups, side), *pre.values()))
    rng = np.random.default_rng(DATA_SEED)
    expand, test = [], []
    for group in np.unique(groups):
        available = np.setdiff1d(np.flatnonzero(groups == group), known)
        extra, held = FIT_EXTRA[side], TEST_PER_GROUP[side]
        draw = rng.choice(available, extra + held, replace=False)
        expand.extend(draw[:extra]); test.extend(draw[extra:])
    return dict(fit=pre['fit'], extra=np.sort(expand), val=pre['cal'], test=np.sort(test))


def match_features(wave, side):
    spec = CONFIG[side]
    shift, size = spec['clean_offset'], spec['length']
    lattice = np.pad(wave, (shift, 0), mode='reflect')[:size] if shift else wave
    scales = spec['scales'] if side == 'wisig' else (512,)
    matchers = [ScaleMatcher(lattice, width, shift) for width in scales]
    features = np.zeros((5, size), dtype=np.float32)
    occupied = np.zeros(size, dtype=np.float32)
    level = np.sqrt(max(front.power(wave), 1e-9))
    for center in spec['centres']:
        donor, width, confidence = max((m.read(lattice, center)[1] for m in matchers), key=lambda r: r[2])
        begin = center - shift - width//2
        selected = slice(begin, begin+width)
        donor_begin = int(donor) - width//2
        template = lattice[donor_begin:donor_begin+width]
        query = wave[selected]
        # Transport is left to the learned network. The envelope is evidence
        # of matching morphology without imposing carrier phase from the donor.
        features[0, selected] += confidence
        features[1, selected] += (donor-center) / size
        features[2, selected] += np.log2(width) / 10.
        features[3, selected] += np.abs(template) / level
        features[4, selected] += np.abs(query-template) / level
        occupied[selected] += 1.
    return features / np.maximum(occupied, 1.)


def front_features(y, side, prior_model, policy):
    physical = observer.physical_observations(y, side, prior_model, policy)
    state = np.column_stack((physical['noise_power'][0], physical['interval'].T, physical['enabled'])).astype(np.float32)
    evidence = np.asarray([match_features(wave, side) for wave in y])
    return dict(y=y.astype(np.complex64), delta=physical['directions'][0], taps=physical['action'],
                state=state, evidence=evidence)


def replay(bank, groups, indices, partition, side):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
    from .observation_gain_train import simulate_packet

    rng = np.random.default_rng(DATA_SEED)
    full_matrix = partition in ('test', 'test-noise')
    columns = [[] for _ in range(5)]
    for i, source_index in enumerate(indices):
        x = bank['clean'][int(source_index)].numpy()
        x = (x / np.sqrt(front.power(x))).astype(np.complex64)
        scenes = range(len(study.SCENES)) if full_matrix else (0, *rng.choice(np.arange(1, 7), 2, replace=False))
        for scene in scenes:
            if scene == 0:
                ref, observation, noiseless = x, x, x
            else:
                _, ref, (observation, _), noiseless, _ = simulate_packet(
                    x, bank['physical_u_rows'][int(source_index)], int(groups[source_index]), study.SCENES[scene],
                    False, *study.RF[side], study.POLICY, split=f'recovery-{side}-{partition}')
            for target, word in zip(columns, (ref, observation, noiseless, source_index, scene), strict=True):
                target.append(word)
        if (i+1) % 120 == 0 or i+1 == len(indices):
            print(f'REPLAY {side} {partition} {i+1}/{len(indices)}', flush=True)
    return dict(zip(('x', 'y', 'z', 'index', 'scene'), map(np.asarray, columns), strict=True))


def prepare(side, source, prior, policy_path, root, part, target):
    bank, groups = load_bank(source, side)
    indices = safe_split(groups, side)
    model = joblib.load(prior / 'fitted.joblib')
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    if model['side'] != side or policy['side'] != side:
        raise ValueError('Recovery side must use its own frozen observer')
    if part in ('fit', 'val'):
        stem = 'fit' if part == 'fit' else 'cal'
        samples = study.load_npz(prior / f'{stem}-received.npz')
        truth = study.load_npz(prior / f'{stem}-truth.npz')
        study.aligned(samples, truth)
        if str(samples['side']) != side or not np.array_equal(np.unique(samples['index']), indices[part]):
            raise ValueError('Mismatch with the registered source calibration role')
        rows = dict(y=samples['y'], x=truth['x'], z=truth['z'], index=samples['index'], scene=samples['scene'])
        if part == 'fit':
            new = replay(bank, groups, indices['extra'], 'fit-extra', side)
            rows = {key: np.concatenate((values, new[key])) for key, values in rows.items()}
    else:
        selected = indices['test']
        if target == 'z':
            existing = np.concatenate((*indices.values(), study.select(groups, side)['held'],
                                       observer.new_ids(groups, side), panel(groups, CONFIG[side]['per_group'])))
            rng = np.random.default_rng(DATA_SEED + 3)
            selected = np.sort(np.concatenate([
                rng.choice(np.setdiff1d(np.flatnonzero(groups == group), existing), TEST_PER_GROUP[side], replace=False)
                for group in np.unique(groups)
            ]))
        rows = replay(bank, groups, selected, 'test-noise' if target == 'z' else 'test', side)
    values = front_features(rows['y'], side, model, policy)
    identity = dict(side=side, target=target, index=rows['index'], scene=rows['scene'], group=groups[rows['index']])
    print('OBSERVATIONS_READY', side, part, len(rows['index']), flush=True)
    if part == 'test':
        study.save_npz(root / 'test-input.npz', **identity, **values)
        study.save_npz(root / 'test-truth.npz', **identity, x=rows['x'], z=rows['z'])
    else:
        study.save_npz(root / f'{part}.npz', **identity, **values, x=rows[target])


FIELDS = ('y', 'delta', 'taps', 'state', 'evidence')


def tensor_rows(data, indices, device):
    return tuple(torch.from_numpy(data[key][indices]).to(device) for key in FIELDS)


def nmse(output, target):
    return (output-target).abs().square().mean(-1) / target.abs().square().mean(-1).clamp_min(1e-9)


def spectrum_loss(x, target):
    result = 0.
    for width in (32, 128):
        nx = torch.fft.fft(x.reshape(len(x), -1, width), norm='ortho').abs()
        tx = torch.fft.fft(target.reshape(len(target), -1, width), norm='ortho').abs()
        result = result + (nx-tx).square().mean(dim=(-1,-2))
    return .5 * result


def checkpoints(model, out, config, best_step, best_score):
    with (out / 'model.pt').open('xb') as handle:
        torch.save(dict(config=config, state=model.state_dict(), best_step=best_step, best_score=best_score), handle)


@torch.no_grad()
def validation(model, data, device, batch):
    model.eval()
    values = []
    ids = np.flatnonzero(data['scene'] != 0)
    for start in range(0, len(ids), batch):
        rows = ids[start:start+batch]
        x = torch.from_numpy(data['x'][rows]).to(device)
        args = tensor_rows(data, rows, device)
        pred = model(*args)
        objective = nmse(pred, x)
        if model.noise_only:
            objective = objective / nmse(args[0], x).clamp_min(1e-8)
        values.append(objective.cpu().numpy())
    model.train()
    return float(np.concatenate(values).mean())


def train(side, method, root, out, steps, batch, width, depth, device, target):
    torch.manual_seed(MODEL_SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    train_data = study.load_npz(root / 'fit.npz')
    val = study.load_npz(root / 'val.npz')
    if (str(train_data['side']) != side or str(val['side']) != side
            or str(train_data.get('target', 'x')) != target or str(val.get('target', 'x')) != target
            or np.intersect1d(train_data['index'], val['index']).size):
        raise ValueError('Recovery fit and selection require disjoint physical IQ')
    model = recovery.SharedIQRecovery(method, width, depth, noise_only=target == 'z').to(device)
    config = dict(method=method, width=width, depth=depth, side=side, seed=MODEL_SEED,
                  steps=steps, batch=batch, device=device, target=target,
                  parameters=sum(p.numel() for p in model.parameters()))
    study.write_json(out / 'config.json', config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
    ids = np.flatnonzero(train_data['state'][:, 3] > 0)
    rng = np.random.default_rng(MODEL_SEED)
    best, state, when = np.inf, None, 0
    print('FIT_START', side, method, len(np.unique(train_data['index'])), len(ids), config['parameters'], flush=True)
    evaluate_every = max(20, steps//5)
    for step in range(1, steps+1):
        rows = rng.choice(ids, batch, replace=False)
        args = tensor_rows(train_data, rows, device)
        x = torch.from_numpy(train_data['x'][rows]).to(device)
        optimizer.zero_grad(set_to_none=True)
        if method == 'flow':
            clock = torch.rand(len(rows), device=device)
            loss = model.flow_training(*args, x, clock).mean()
        else:
            out_wave = model(*args)
            if model.noise_only:
                noise = (args[0]-x).abs().square().mean(-1).clamp_min(1e-8)
                loss = (((out_wave-x).abs().square().mean(-1) + .12*spectrum_loss(out_wave, x))/noise).mean()
            else:
                loss = (nmse(out_wave, x) + .12 * spectrum_loss(out_wave, x)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite recovery loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step(); scheduler.step()
        if step == 1 or step % evaluate_every == 0 or step == steps:
            metric = validation(model, val, device, batch)
            if metric < best:
                best, when = metric, step
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f'FIT {side} {method} {step}/{steps} loss={float(loss):.7f} val_nmse={metric:.7f}', flush=True)
    model.load_state_dict(state)
    checkpoints(model, out, config, when, best)
    print('RECOVERY_FROZEN', side, method, when, best, flush=True)


def linear_map(y, delta, taps, state):
    index = recovery.fir_indices(y.shape[-1], 4, y.device)
    x = y + delta
    bound = taps.abs().sum(-1, keepdim=True).square().clamp_min(1.)
    for _ in range(4):
        data = recovery.adjoint(y - recovery.receive(x, taps, index), taps, index)
        x = x + .65 * (data - .35*(x - y - delta)) / bound
    return torch.where(state[:, 3:4].bool(), x, y)


def restore_model(folder, side, device):
    saved = torch.load(folder / 'model.pt', weights_only=True, map_location=device)
    config = saved['config']
    if config['side'] != side:
        raise ValueError('The restoration checkpoint belongs to another dataset')
    model = recovery.SharedIQRecovery(config['method'], config['width'], config['depth'],
                                      noise_only=config.get('target') == 'z').to(device)
    model.load_state_dict(saved['state'], strict=True)
    return model.eval()


@torch.inference_mode()
def predict(side, root, out, batch, device):
    start = time.monotonic()
    model = restore_model(out, side, device)
    data = study.load_npz(root / 'test-input.npz')
    target = str(data.get('target', 'x'))
    if (str(data['side']) != side or model.noise_only != (target == 'z')
            or len(np.unique(data['index']))*len(study.SCENES) != len(data['index'])):
        raise ValueError('Expected the full registered test views of this side')
    decisions = []
    for frame in np.array_split(np.arange(len(data['y'])), (len(data['y'])+batch-1)//batch):
        args = tensor_rows(data, frame, device)
        y, delta, taps, state, _ = args
        result = model(*args)
        controls = (y, y+delta, linear_map(y, delta, taps, state))
        waves = torch.stack((*controls, result), dim=1)
        if not waves.isfinite().all():
            raise FloatingPointError('Recovery generated nonfinite output')
        decisions.append(waves.cpu().numpy())
    study.save_npz(out / 'prediction.npz', side=side, target=target, index=data['index'], scene=data['scene'], group=data['group'],
                   methods=(*CONTROL, model.method), restored=np.concatenate(decisions))
    print('BLIND_RECOVERY_PREDICTIONS_FROZEN', side, model.method, len(data['index']), time.monotonic()-start, flush=True)


def score(side, root, out):
    p = study.load_npz(out / 'prediction.npz')
    n = len(np.unique(p['index']))
    if (str(p['side']) != side or len(p['scene']) != 7*n
            or not np.array_equal(p['scene'], np.tile(np.arange(7), n))
            or not np.array_equal(p['index'], np.repeat(np.unique(p['index']), 7))
            or p['restored'].shape != (7*n, len(CONTROL)+1, CONFIG[side]['length'])):
        raise ValueError('Incomplete blind prediction matrix')
    truth = study.load_npz(root / 'test-truth.npz')
    study.aligned(p, truth)
    waves = p['restored']
    reference = str(truth.get('target', 'x'))
    if str(p.get('target', 'x')) != reference:
        raise ValueError('Prediction and independent score use different target contracts')
    target = truth[reference][:, None]
    energy = front.power(waves[:, :1] - target).clip(1e-8) if reference == 'z' else front.power(target)
    error = front.power(waves - target) / energy
    clean, practical = p['scene'] == 0, p['scene'] != 0
    groups = p['group'][clean]
    gain = error[:, :len(CONTROL)] - error[:, -1:]
    phase = np.sum(waves.conj() * target, axis=-1, keepdims=True)
    aligned = front.power(waves * phase / np.maximum(np.abs(phase), 1e-8) - target) / energy
    metrics = dict(dataset=side, target=reference, packets=n, methods=p['methods'].tolist(),
                   nmse=error[practical].mean(0).tolist(), phase_aligned_nmse=aligned[practical].mean(0).tolist(),
                   by_scene={scene: error[p['scene']==i].mean(0).tolist() for i, scene in enumerate(study.SCENES)},
                   paired_gain_vs_controls={name: study.paired(gain[practical, i].reshape(n,6).mean(1), groups)
                                            for i, name in enumerate(CONTROL)},
                   harm_vs_front=int((gain[practical, 1] < -1e-6).sum()),
                   clean_waveform_changed=int(np.any(waves[clean, 0] != waves[clean, -1], axis=-1).sum()))
    if side == 'lora':
        w24 = study.w24_center_readout
        wtarget = w24(truth[reference])
        ref_energy = (front.power(w24(waves[:, 0])-wtarget).clip(1e-8)
                      if reference == 'z' else front.power(wtarget))
        werror = np.stack([front.power(w24(waves[:, i])-wtarget)/ref_energy for i in range(waves.shape[1])], 1)
        metrics['w24_nmse'] = werror[practical].mean(0).tolist()
        metrics['w24_paired_gain_vs_front'] = study.paired((werror[practical, 1]-werror[practical, -1]).reshape(n,6).mean(1), groups)
    study.write_json(out / 'score.json', metrics)
    print('INDEPENDENT_RECOVERY_SCORE_COMPLETE', side, p['methods'][-1], n, metrics['nmse'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'predict', 'score'))
    parser.add_argument('side', choices=CONFIG)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--part', choices=('fit','val','test'))
    parser.add_argument('--method', choices=recovery.METHODS)
    parser.add_argument('--steps', type=int, default=240)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target', choices=('x','z'), default='x')
    a = parser.parse_args()
    if a.stage == 'prepare':
        prepare(a.side, a.source, a.prior, a.policy, a.root, a.part, a.target)
    elif a.stage == 'train':
        train(a.side, a.method, a.root, a.out, a.steps, a.batch, a.width, a.depth, a.device, a.target)
    elif a.stage == 'predict':
        predict(a.side, a.root, a.out, a.batch, a.device)
    else:
        score(a.side, a.root, a.out)


if __name__ == '__main__':
    main()
