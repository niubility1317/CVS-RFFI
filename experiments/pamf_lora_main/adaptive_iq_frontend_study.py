"""Run separate source-U fit, calibration, blind prediction and scoring for each IQ front end."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from . import adaptive_iq_frontend as front
from .observation_window_probe import CONFIG, load_bank, panel


SEED = 2026121007
SIZES = {'wisig': (24, 8, 12), 'lora': (72, 24, 36)}
RF = {'wisig': (25_000_000, 2_462_000_000), 'lora': (1_000_000, 868_100_000)}
POLICY = dict(disturbance_seed=SEED+10, receiver_seed=SEED+11, noise_seed=SEED+12, reference_snr_db=30.)
SCENES = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
          'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')


def select(groups, side):
    excluded = panel(groups, CONFIG[side]['per_group'])
    rng = np.random.default_rng(SEED)
    cuts = np.cumsum(SIZES[side])
    pieces = [np.split(rng.choice(np.setdiff1d(np.flatnonzero(groups == g), excluded), cuts[-1], replace=False),
                       cuts[:-1]) for g in np.unique(groups)]
    return {name: np.sort(np.concatenate(indices))
            for name, indices in zip(('fit', 'cal', 'held'), zip(*pieces, strict=True), strict=True)}


def save_npz(path, **values):
    with path.open('xb') as handle:
        np.savez(handle, **values)


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def write_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(encoded)


def generate(bank, groups, side, root, partition, selected=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
    from .observation_gain_train import simulate_packet

    if selected is None:
        selected = select(groups, side)[partition]
    full_replay = partition in ('held', 'confirm')
    rng = np.random.default_rng(SEED+20)
    cases = rng.permutation(np.resize(np.arange(1, len(SCENES)), len(selected)))
    x, y, second, z, probe, target_probe, indices, views = ([] for _ in range(8))
    for position, index in enumerate(selected):
        raw = bank['clean'][int(index)].numpy()
        raw = (raw / np.sqrt(front.power(raw))).astype(np.complex64)
        phase = rng.uniform(-np.pi, np.pi, len(raw))
        u = np.fft.ifft(np.abs(np.fft.fft(raw)) * np.exp(1j * phase)).astype(np.complex64)
        design = range(len(SCENES)) if full_replay else (0, cases[position])
        for scene in design:
            if scene == 0:
                ref, obs, new, signal, action_probe = raw, raw, raw, raw, u
            else:
                values = simulate_packet(raw, bank['physical_u_rows'][int(index)], int(groups[index]),
                                         SCENES[scene], False, *RF[side], POLICY,
                                         split=f'adaptive-front-{side}-{partition}', oracle=full_replay)
                _, ref, (obs, new), signal, _ = values[:5]
                action_probe = values[5](u) if full_replay else u
            x.append(ref); y.append(obs); second.append(new); z.append(signal)
            probe.append(u); target_probe.append(action_probe); indices.append(index); views.append(scene)
        if position % 60 == 59 or position == len(selected) - 1:
            print(f'GENERATED {side} {partition} {position + 1}/{len(selected)}', flush=True)
    identity = dict(index=np.asarray(indices), scene=np.asarray(views), side=side)
    save_npz(root / f'{partition}-received.npz', y=np.asarray(y), **identity)
    save_npz(root / f'{partition}-truth.npz', x=np.asarray(x), z=np.asarray(z), second=np.asarray(second),
             probe=np.asarray(probe), target_probe=np.asarray(target_probe), **identity)


def true_match(clean, side, centers, hidden=True):
    spec = CONFIG[side]
    preds = []
    for i, center in enumerate(spec['centres']):
        offsets = front.matching_layout(side, center)[-1] if hidden else front.center_offsets(spec['core'])
        offsets = offsets - spec['clean_offset']
        refs = clean[centers[i, :, None].astype(int) + offsets]
        query = clean[center + offsets]
        preds.append(np.abs(front.cross(refs, query)))
    return np.asarray(preds).clip(0, 1)


def features(y, side):
    return tuple(np.asarray(column) for column in zip(*(
        front.packet_features(wave, front.SPECTRAL_WIDTHS[side][1]) for wave in y), strict=True))


def aligned(received, truth):
    if any(not np.array_equal(received[key], truth[key]) for key in ('side', 'index', 'scene')):
        raise ValueError('Observation and score-side physical rows differ')


def fit(bank, groups, side, root):
    ids = select(groups, side)
    match_features, match_targets = [], []
    for index in ids['fit']:
        evidence, links, _ = front.matching_evidence(bank['left'][int(index)].numpy(), side)
        match_features.append(evidence.reshape(-1, evidence.shape[-1]))
        match_targets.append(true_match(bank['clean'][int(index)].numpy(), side, links[..., 0]).ravel())
    match_model = front.fit_regressor(np.concatenate(match_features), np.concatenate(match_targets))
    matches = []
    for index in ids['cal']:
        record = front.calibrated_matches(bank['left'][int(index)].numpy(), side, match_model)
        clean = bank['clean'][int(index)].numpy()
        centers = np.stack([edge[:, 0] for edge in record.values()], axis=1)
        matches.append(true_match(clean, side, centers, hidden=False).mean(0))
    mean_match = dict(zip(record, np.mean(matches, axis=0, dtype=np.float64).tolist(), strict=True))
    fixed = [name for name in record if 'adaptive' not in name and 'near_only' not in name]
    fixed_name = max(fixed, key=mean_match.get)
    route = max((fixed_name, 'adaptive'), key=mean_match.get)

    train = load_npz(root / 'fit-received.npz')
    truth = load_npz(root / 'fit-truth.npz')
    cal = load_npz(root / 'cal-received.npz')
    cal_truth = load_npz(root / 'cal-truth.npz')
    for obs, labels, where in ((train, truth, 'fit'), (cal, cal_truth, 'cal')):
        aligned(obs, labels)
        if not np.array_equal(np.unique(obs['index']), ids[where]):
            raise ValueError('Expected only the registered fitting or calibration physical IDs')
    fx, _, p = features(train['y'], side)
    relative = front.power(train['y'] - truth['z']) / p
    noise_model = front.fit_regressor(fx, np.log(np.maximum(relative, 1e-7)))
    active = train['scene'] != 0
    constant = float(np.median(relative[active]))
    action_target = np.stack([front.fit_action_target(x, z) for x, z in zip(truth['x'], truth['z'], strict=True)])
    action_model = front.fit_action_model(fx, action_target)
    fixed_action = front.pack_action(action_target[active].mean(0))
    cx, _, cp = features(cal['y'], side)
    estimate = np.exp(noise_model.predict(cx))
    cal_signal = cal['scene'] != 0
    actual = front.power(cal['y'] - cal_truth['z']) / cp
    guard = float(np.quantile(estimate[~cal_signal], .95, method='higher'))
    spread = float(np.quantile(np.abs(np.log(estimate[cal_signal]) - np.log(np.maximum(actual[cal_signal], 1e-7))),
                               .90, method='higher'))
    variances = estimate * cp * (estimate > guard)
    scales = {}
    for width in front.SPECTRAL_WIDTHS[side]:
        proposal = np.stack([front.spectral_direction(y, v, width) for y, v in zip(cal['y'], variances, strict=True)])
        err = front.power(cal['y'] + proposal - cal_truth['z'])
        ref = np.maximum(front.power(cal['y'] - cal_truth['z']), front.EPS)
        scales[width] = float(np.mean((err / ref)[cal_signal]))
    spectral_width = min(scales, key=scales.get)
    model = dict(side=side, matches=match_model, noise=noise_model, action=action_model, fixed_action=fixed_action,
                 baseline=fixed_name, match_route=route, constant=constant, guard=guard, spread=spread, width=spectral_width)
    with (root / 'fitted.joblib').open('xb') as file:
        joblib.dump(model, file)
    write_json(root / 'calibration.json', dict(side=side, counts={key: len(value) for key, value in ids.items()},
               selected_match=route, structural_baseline=fixed_name, match_mean=mean_match, clean_guard=guard,
               noise_log_interval_halfwidth=spread, selected_spectral_width=spectral_width, direction_scales=scales))
    print(f'CALIBRATION_FROZEN {side} {route} {spectral_width}', flush=True)


def predict(bank, groups, side, root):
    model = joblib.load(root / 'fitted.joblib')
    if model['side'] != side:
        raise ValueError('Frontend fit belongs to another IQ contract')
    selected = select(groups, side)['held']
    bank_records = [front.calibrated_matches(bank['left'][int(i)].numpy(), side, model['matches']) for i in selected]
    structural = np.asarray([list(row.values()) for row in bank_records]).transpose(0, 2, 1, 3)
    data = load_npz(root / 'held-received.npz')
    labels = np.arange(len(SCENES))
    if (str(data['side']) != side or not np.array_equal(data['index'], np.repeat(selected, len(labels)))
            or not np.array_equal(data['scene'], np.tile(labels, len(selected)))):
        raise ValueError('Held received coverage is incomplete or misordered')
    y = data['y']
    stats, outer, p = features(y, side)
    relative = np.exp(model['noise'].predict(stats))
    noise = relative * p
    fixed = model['constant'] * p
    variances = np.asarray((noise * (relative > model['guard']), fixed, outer))
    proposals = np.asarray([[front.spectral_direction(wave, v, model['width'])
                             for wave, v in zip(y, per_packet, strict=True)] for per_packet in variances])
    action = front.pack_action(model['action'].predict(stats))
    save_npz(root / 'held-predictions.npz', index=data['index'], scene=data['scene'], side=side,
             structural_index=selected, structure=structural, match_methods=list(bank_records[0]),
             dose_modes=('adaptive', 'fixed_variance', 'outer_band'), directions=proposals,
             noise_power=np.asarray((noise, fixed, outer)), enabled=relative > model['guard'],
             interval=np.stack((noise * np.exp(-model['spread']), noise * np.exp(model['spread']))),
             action=action, fixed_action=model['fixed_action'])
    print(f'HELD_PREDICTIONS_FROZEN {side} {len(selected)} {len(y)}', flush=True)


def paired(diff, groups):
    values = np.asarray(diff, dtype=np.float64)
    strata = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(SEED+21)
    draws = np.concatenate([rng.choice(items, (2000, len(items))) for items in strata], axis=1)
    return dict(mean=float(values.mean()), interval=np.quantile(values[draws].mean(1), [.025, .975]).tolist())


def structure_score(bank, side, pred, calibration, groups):
    names = pred['match_methods'].tolist()
    records = pred['structure']
    indices = pred['structural_index']
    full, hidden = [], []
    for row, index in enumerate(indices):
        clean = bank['clean'][int(index)].numpy()
        centers = records[row, ..., 0]
        full.append(true_match(clean, side, centers, hidden=False))
        hidden.append(true_match(clean, side, centers))
    full, hidden = np.asarray(full), np.asarray(hidden)
    fixed = names.index(calibration['structural_baseline'])
    result = {}
    for i, name in enumerate(names):
        width, trust = records[..., i, 1], records[..., i, -1]
        chosen = np.argsort(-trust.ravel(), kind='stable')[:int(.6 * trust.size)]
        result[name] = dict(average=float(full[..., i].mean()), hidden_average=float(hidden[..., i].mean()),
                            at_60_full=float(full[..., i].ravel()[chosen].mean()),
                            at_60_hidden=float(hidden[..., i].ravel()[chosen].mean()),
                            at_60_full_false_90=float((full[..., i].ravel()[chosen] < .9).mean()),
                            vs_fixed=paired((full[..., i] - full[..., fixed]).mean(1), groups[indices]),
                            by_width={str(w): int((width == w).sum()) for w in CONFIG[side]['scales']})
    return result


def ratio(numerator, denominator):
    return numerator / np.maximum(denominator, front.EPS)


def matched_dose(value, reference):
    return value * np.sqrt(ratio(front.power(reference), front.power(value)))[:, None]


def direction_score(y, z, options, s, groups, comparator_labels=('fixed', 'outer')):
    target = z - y
    actual = front.power(target)
    practical = s != 0
    clean = s == 0
    adaptive = options[0]
    residual = [ratio(front.power(delta - target), actual) for delta in options]
    dot = np.mean((adaptive * target.conj()).real, axis=-1)
    amp = front.power(adaptive)
    cosine = ratio(dot, np.sqrt(amp * actual))
    ref = matched_dose(-y, adaptive)
    alternative = [ref, *(matched_dose(value, adaptive) for value in options[1:])]
    other = [ratio(front.power(delta - target), actual) for delta in alternative]
    w = int(s.max())
    packet_group = groups[clean]
    def average_packet(values):
        return np.asarray(values)[practical].reshape(-1, w).mean(1)

    return dict(residual_by_mode=[float(e[practical].mean()) for e in residual],
                residual_by_scene={SCENES[int(i)]: [float(e[s == i].mean()) for e in residual]
                                   for i in np.unique(s[practical])},
                advantage_raw=paired(1. - average_packet(residual[0]), packet_group),
                **{f'advantage_{label}': paired(average_packet(residual[i] - residual[0]), packet_group)
                   for i, label in enumerate(comparator_labels, start=1)},
                equal_dose_residual=[float(r[practical].mean()) for r in (residual[0], *other)],
                equal_dose_vs_scalar=paired(average_packet(other[0] - residual[0]), packet_group),
                harmful=float((residual[0][practical] > 1.+1e-5).mean()),
                harmful_by_mode=[float((e[practical] > 1.+1e-5).mean()) for e in residual],
                active_cos=float(cosine[practical & (amp > front.EPS)].mean()) if np.any(practical & (amp > front.EPS)) else None,
                nonzero_clean=int((amp[clean] > front.EPS).sum()),
                clean_rms_over_one_pct_by_mode=[int((ratio(front.power(value), front.power(y))[clean] > .01**2).sum())
                                               for value in options],
                clean_rms_over_one_pct=int((ratio(amp, front.power(y))[clean] > .01**2).sum()),
                clean_p95_relative_rms=float(np.quantile(np.sqrt(ratio(amp, front.power(y))[clean]), .95)),
                by_source_group={str(int(group)): float(residual[0][practical & (groups == group)].mean())
                                 for group in np.unique(groups)})


def action_score(x, z, probe, target_probe, action, fixed_action, scenes, groups):
    identity = np.zeros_like(fixed_action)
    identity[front.TAP_RADIUS] = 1.
    valid = slice(front.TAP_RADIUS, -front.TAP_RADIUS)
    trials = dict(unit=identity, fixed_fir=fixed_action, adaptive_fir=action)
    forward = {}
    for name, coefs in trials.items():
        def score(in_iq, out_iq):
            taps = np.broadcast_to(coefs, action.shape)
            response = np.stack([np.einsum('nt,t->n', front.design_matrix(row), h)
                                 for row, h in zip(in_iq, taps, strict=True)])
            return ratio(front.power((response - out_iq)[:, valid]), front.power(out_iq[:, valid]))
        forward[name] = (score(x, z), score(probe, target_probe))
    limits = scenes != 0
    packet_group = groups[~limits]
    deltas = [fixed - learned for fixed, learned in zip(forward['fixed_fir'], forward['adaptive_fir'], strict=True)]
    return dict(nmse={name: {'original': float(original[limits].mean()), 'probe': float(probe_err[limits].mean()),
                             'clean_original': float(original[~limits].mean())}
                      for name, (original, probe_err) in forward.items()},
                adaptive_advantage_vs_fixed={kind: paired(gain[limits].reshape(-1, len(SCENES)-1).mean(1), packet_group)
                                             for kind, gain in zip(('original', 'probe'), deltas, strict=True)})


def w24_center_readout(waves):
    from scipy.signal import resample_poly
    from .data import WINDOW_START
    from .packet_data import PACKET_LEN

    # The historical W24 linear center uses 125 reflected samples of context,
    # resampled to 384 points per native chirp before RMS normalization.
    chirp = 1024
    context = 125
    centers = np.arange(PACKET_LEN // chirp) * chirp + WINDOW_START
    crop = centers[:, None] - context + np.arange(1250)
    crop = np.where(crop < 0, -crop, crop)
    crop = np.where(crop >= PACKET_LEN, 2 * PACKET_LEN - 2 - crop, crop)
    resampled = resample_poly(waves[:, crop], up=48, down=context, axis=-1)
    return resampled[..., 48:432].reshape(len(waves), -1)


def score(bank, groups, side, root):
    pred = load_npz(root / 'held-predictions.npz')
    selected = select(groups, side)['held']
    if (str(pred['side']) != side or not np.array_equal(pred['structural_index'], selected)
            or not np.array_equal(pred['index'], np.repeat(selected, len(SCENES)))
            or not np.array_equal(pred['scene'], np.tile(np.arange(len(SCENES)), len(selected)))
            or not np.isfinite(pred['directions']).all() or not np.isfinite(pred['action']).all()):
        raise ValueError('Independent scoring requires the complete frozen predictions')
    data = load_npz(root / 'held-received.npz')
    truth = load_npz(root / 'held-truth.npz')
    aligned(pred, data)
    aligned(pred, truth)
    y, z, s = data['y'], truth['z'], pred['scene']
    received_groups = groups[data['index']]
    cal = json.loads((root / 'calibration.json').read_text(encoding='utf-8'))
    actual = front.power(y-z)
    replica = front.power(y-truth['second']) / 2.
    valid = s != 0
    sigma = pred['noise_power'][:, valid]
    error = np.abs(10. * np.log10(ratio(sigma, actual[valid])))
    lower, upper = pred['interval']
    replica_relative = replica[valid] / np.maximum(actual[valid], front.EPS)
    variance = dict(abs_db_mean=error.mean(1).tolist(), abs_db_median=np.median(error, axis=1).tolist(),
                    abs_db_mean_by_scene={SCENES[int(i)]: error[:, s[valid] == i].mean(1).tolist()
                                          for i in np.unique(s[valid])},
                    adaptive_advantage_db_vs_fixed=paired((error[1] - error[0]).reshape(-1, 6).mean(1), groups[selected]),
                    adaptive_advantage_db_vs_outer=paired((error[2] - error[0]).reshape(-1, 6).mean(1), groups[selected]),
                    interval_coverage=float(((actual >= lower) & (actual <= upper))[valid].mean()),
                    interval_halfwidth_db=float(10. / np.log(10.) * cal['noise_log_interval_halfwidth']),
                    enabled_practical=float(pred['enabled'][valid].mean()), enabled_clean=int(pred['enabled'][~valid].sum()),
                    on_twin_power_ratio=np.quantile(replica_relative, [.1, .5, .9]).tolist())
    result = dict(dataset=side, n=len(selected), n_simulated=len(s), dose_modes=pred['dose_modes'].tolist(),
                  structure=structure_score(bank, side, pred, cal, groups),
                  noise=variance, direction=direction_score(y, z, pred['directions'], s, received_groups),
                  action=action_score(truth['x'], z, truth['probe'], truth['target_probe'], pred['action'],
                                      pred['fixed_action'], s, received_groups))
    if side == 'lora':
        result['w24_direction'] = direction_score(w24_center_readout(y), w24_center_readout(z),
                                                   [w24_center_readout(d) for d in pred['directions']], s, received_groups)
    write_json(root / 'held-score.json', result)
    print(f'INDEPENDENT_SCORE_COMPLETE {side} {len(selected)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'fit', 'predict', 'score'))
    parser.add_argument('side', choices=CONFIG)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partition', choices=('fit', 'cal', 'held'))
    args = parser.parse_args()
    bank, groups = load_bank(args.source, args.side)
    if args.stage == 'generate':
        if args.partition is None:
            parser.error('generate requires a partition')
        generate(bank, groups, args.side, args.root, args.partition)
    else:
        {'fit': fit, 'predict': predict, 'score': score}[args.stage](bank, groups, args.side, args.root)


if __name__ == '__main__':
    main()
