"""Freeze and independently test the selected IQ-only observation policy on new physical packets."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from . import adaptive_iq_frontend as front
from . import adaptive_iq_frontend_study as study
from .observation_window_probe import CONFIG, load_bank, panel


SEED = 2026121049
MATCH = {'wisig': 'prior_adaptive_crosschecked', 'lora': 'prior_fixed_512'}
BASE = {'wisig': 'prior_fixed_16', 'lora': 'prior_fixed_512'}
NOISE = {'wisig': 'learned', 'lora': 'outer_band'}
PANEL = {'wisig': 8, 'lora': 24}
COMPARATORS = ('guarded_learned', 'guarded_constant', 'outer_unguarded')


def new_ids(groups, side):
    excluded = np.concatenate((panel(groups, CONFIG[side]['per_group']), *study.select(groups, side).values()))
    rng = np.random.default_rng(SEED)
    return np.sort(np.concatenate([
        rng.choice(np.setdiff1d(np.flatnonzero(groups == g), excluded), PANEL[side], replace=False)
        for g in np.unique(groups)
    ]))


def freeze_policy(side, groups, parent, root):
    model = joblib.load(parent / 'fitted.joblib')
    source = study.load_npz(parent / 'cal-received.npz')
    labels = study.load_npz(parent / 'cal-truth.npz')
    study.aligned(source, labels)
    if (model['side'] != side or str(source['side']) != side
            or not np.array_equal(np.unique(source['index']), study.select(groups, side)['cal'])):
        raise ValueError('Use only the same side frozen model and its original calibration rows')
    stat, outer, signal = study.features(source['y'], side)
    log_prediction = model['noise'].predict(stat)
    clean = source['scene'] == 0
    upper_clean = float(log_prediction[clean].max())
    lower_practical = float(np.quantile(log_prediction[~clean], .05))
    if upper_clean >= lower_practical:
        raise ValueError('Original calibration does not separate the clean guard')
    guard = float(np.exp(.5 * (upper_clean + lower_practical)))
    sigma = np.exp(log_prediction) * signal if NOISE[side] == 'learned' else outer
    actual = front.power(source['y'] - labels['z'])
    log_error = np.abs(np.log(study.ratio(sigma[~clean], actual[~clean])))
    order = min(len(log_error), int(np.ceil(.90 * (len(log_error)+1)))) - 1
    margin = float(np.sort(log_error)[order])
    policy = dict(side=side, selected_match=MATCH[side], structural_baseline=BASE[side], noise_source=NOISE[side],
                  dose_source='outer_band', guard=guard, noise_log_margin=margin, spectral_width=model['width'],
                  calibration_packets=int(clean.sum()), clean_max_relative=float(np.exp(upper_clean)),
                  practical_p05_relative=float(np.exp(lower_practical)), selected_ids=new_ids(groups, side).tolist())
    study.write_json(root / 'policy.json', policy)
    print(f'POLICY_FROZEN {side} {guard:.7g}', flush=True)


def physical_observations(y, side, model, policy, *, controls=False):
    """Native IQ bypass plus guarded response, variance and proposal; input is aligned received IQ."""
    stat, outer, p = study.features(y, side)
    relative = np.exp(model['noise'].predict(stat))
    learned = relative * p
    enabled = relative > policy['guard']
    noise = learned if policy['noise_source'] == 'learned' else outer
    action = front.pack_action(model['action'].predict(stat))
    identity = np.zeros_like(model['fixed_action'])
    identity[front.TAP_RADIUS] = 1.
    variances = (outer * enabled,)
    if controls:
        variances += (learned * enabled, model['constant'] * p * enabled, outer)
    edits = np.asarray([[front.spectral_direction(wave, variance, policy['spectral_width'])
                         for wave, variance in zip(y, row, strict=True)] for row in variances])
    margin = policy['noise_log_margin']
    return dict(action=np.where(enabled[:, None], action, identity), enabled=enabled, directions=edits,
                noise_power=np.asarray((noise, learned, outer)),
                interval=np.stack((noise * np.exp(-margin), noise * np.exp(margin))))


def match_aligned_input(iq, side, model):
    shift = CONFIG[side]['clean_offset']
    # The verified matcher uses the old cache lattice and excludes the
    # synthetic prefix. Convert sample coordinates back at the API boundary.
    view = np.pad(iq, (shift, 0), mode='reflect')[:len(iq)] if shift else iq
    return front.calibrated_matches(view, side, model['matches'])


def observe(iq, side, model, policy):
    """Use a frozen side-specific policy on one packet without changing the supplied IQ."""
    spec = CONFIG[side]
    if (model['side'] != side or policy['side'] != side or iq.shape != (spec['length'],)
            or not np.iscomplexobj(iq) or not np.isfinite(iq).all()):
        raise ValueError('Expected same-side finite complex native packet IQ')
    if not np.any(iq):
        raise ValueError('A silent packet has no observation evidence')
    info = physical_observations(iq[None], side, model, policy)
    shift = spec['clean_offset']
    matches = match_aligned_input(iq, side, model)[policy['selected_match']][:, [0, 1, 4]]
    matches[:, 0] -= shift
    return dict(received_iq=iq, structural_centers=tuple(c - shift for c in spec['centres']), structural_edges=matches,
                action=info['action'][0], noise_power=float(info['noise_power'][0, 0]),
                noise_interval=info['interval'][:, 0], correction_enabled=bool(info['enabled'][0]),
                direction=info['directions'][0, 0])


def predict(bank, groups, side, parent, root):
    policy = json.loads((root / 'policy.json').read_text(encoding='utf-8'))
    model = joblib.load(parent / 'fitted.joblib')
    selected = new_ids(groups, side)
    received = study.load_npz(root / 'confirm-received.npz')
    labels = np.arange(len(study.SCENES))
    if (model['side'] != side or policy['side'] != side or str(received['side']) != side
            or not np.array_equal(selected, policy['selected_ids'])
            or not np.array_equal(received['index'], np.repeat(selected, len(labels)))
            or not np.array_equal(received['scene'], np.tile(labels, len(selected)))):
        raise ValueError('Confirmation policy, model and received rows must match')
    bank_records = [front.calibrated_matches(bank['left'][int(i)].numpy(), side, model['matches']) for i in selected]
    records = np.asarray([list(row.values()) for row in bank_records]).transpose(0, 2, 1, 3)
    same_input = [list(match_aligned_input(iq, side, model).values()) for iq in received['y']]
    physical = physical_observations(received['y'], side, model, policy, controls=True)
    study.save_npz(root / 'confirm-predictions.npz', side=side, index=received['index'], scene=received['scene'],
                   structural_index=selected, structure=records, match_methods=list(bank_records[0]),
                   same_input_structure=np.asarray(same_input).transpose(0, 2, 1, 3),
                   fixed_action=model['fixed_action'], **physical)
    print(f'CONFIRMATION_PREDICTIONS_FROZEN {side} {len(selected)}', flush=True)


def same_input_score(pred, truth, side, policy, groups):
    names = pred['match_methods'].tolist()
    routes = list(dict.fromkeys((policy['selected_match'], policy['structural_baseline'], 'adaptive',
                                'prior_adaptive_crosschecked')))
    indices = [names.index(route) for route in routes]
    record = pred['same_input_structure'][:, :, indices, 0]
    measurements = np.asarray([study.true_match(wave, side, centers, hidden=False).mean(0)
                               for wave, centers in zip(truth['x'], record, strict=True)])
    scenes = pred['scene']
    baseline = routes.index(policy['structural_baseline'])
    values = measurements[scenes != 0].reshape(-1, len(study.SCENES)-1, len(routes)).mean(1)
    return {name: dict(by_scene={study.SCENES[i]: float(measurements[scenes == i, col].mean())
                                 for i in range(len(study.SCENES))},
                       vs_fixed_practical=study.paired(values[:, col] - values[:, baseline], groups))
            for col, name in enumerate(routes)}


def score(bank, groups, side, root):
    pred = study.load_npz(root / 'confirm-predictions.npz')
    selected = new_ids(groups, side)
    if (str(pred['side']) != side or not np.array_equal(pred['structural_index'], selected)
            or not np.array_equal(pred['index'], np.repeat(selected, len(study.SCENES)))
            or not np.array_equal(pred['scene'], np.tile(np.arange(len(study.SCENES)), len(selected)))
            or not np.isfinite(pred['directions']).all() or not np.isfinite(pred['action']).all()):
        raise ValueError('Complete confirmation predictions must be frozen before connecting truth')
    policy = json.loads((root / 'policy.json').read_text(encoding='utf-8'))
    data = study.load_npz(root / 'confirm-received.npz')
    truth = study.load_npz(root / 'confirm-truth.npz')
    study.aligned(pred, data)
    study.aligned(pred, truth)
    y, z, s = data['y'], truth['z'], pred['scene']
    clean, active = s == 0, s != 0
    received_groups = groups[pred['index']]
    actual = front.power(y-z)
    error = np.abs(10. * np.log10(study.ratio(pred['noise_power'][:, active], actual[active])))
    lower, upper = pred['interval']
    direction = study.direction_score(y, z, pred['directions'], s, received_groups, COMPARATORS)
    actions = study.action_score(truth['x'], z, truth['probe'], truth['target_probe'], pred['action'],
                                 pred['fixed_action'], s, received_groups)
    result = dict(side=side, n=len(selected), views=len(s), selected_match=policy['selected_match'],
                  structural_baseline=policy['structural_baseline'], noise_source=policy['noise_source'],
                  spectral_width=policy['spectral_width'], guard_clean_activated=int(pred['enabled'][clean].sum()),
                  guard_practical_activated=int(pred['enabled'][active].sum()),
                  direction_modes=('selected_guarded_outer', *COMPARATORS),
                  structure=study.structure_score(bank, side, pred, policy, groups), direction=direction, action=actions,
                  same_input_structure=same_input_score(pred, truth, side, policy, groups[selected]),
                  noise_abs_db_mean=error.mean(1).tolist(),
                  noise_interval_coverage=float(((actual >= lower) & (actual <= upper))[active].mean()),
                  noise_interval_halfwidth_db=float(10. / np.log(10.) * policy['noise_log_margin']))
    if side == 'lora':
        w24 = study.w24_center_readout
        result['w24_direction'] = study.direction_score(w24(y), w24(z), [w24(d) for d in pred['directions']],
                                                         s, received_groups, COMPARATORS)
    study.write_json(root / 'confirm-score.json', result)
    print(f'INDEPENDENT_CONFIRMATION_COMPLETE {side} {len(selected)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('policy', 'generate', 'predict', 'score'))
    parser.add_argument('side', choices=CONFIG)
    parser.add_argument('source', type=Path)
    parser.add_argument('parent', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    bank, groups = load_bank(args.source, args.side)
    if args.stage == 'policy':
        freeze_policy(args.side, groups, args.parent, args.root)
    elif args.stage == 'generate':
        policy = json.loads((args.root / 'policy.json').read_text(encoding='utf-8'))
        selected = new_ids(groups, args.side)
        if policy['side'] != args.side or not np.array_equal(selected, policy['selected_ids']):
            raise ValueError('Freeze the same-side policy before generating confirmation views')
        study.generate(bank, groups, args.side, args.root, 'confirm', selected)
    elif args.stage == 'predict':
        predict(bank, groups, args.side, args.parent, args.root)
    else:
        score(bank, groups, args.side, args.root)


if __name__ == '__main__':
    main()
