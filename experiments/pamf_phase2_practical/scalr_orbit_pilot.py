"""SCALR phase/competition pilot. Train on support, then freeze all rows before scoring."""
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from . import phase_orbit, scalr_pilot as pilot
from .episodic_experiment import split_rows
from .episodic_io import load_task
from .io import read, require, write
from .milkr import scalr_orbit as method
from .milkr.prior_fusion import head_columns
from .r42_suite_worker import _decisions, array_bytes, subset
from .teacher_features import probabilities

CONFIG = 'configs/pamf_phase2_scalr_orbit_20261213.json'
MARGIN = 'configs/pamf_phase2_scalr_margin_20261213.json'


def solver(cfg):
    if cfg.get('solver') == 'dual':
        if cfg.get('continuous'):
            from .milkr import scalr_continuous
            return scalr_continuous
        from .milkr import scalr_dual
        return scalr_dual
    if cfg.get('solver') == 'risk':
        from .milkr import scalr_risk
        return scalr_risk
    if cfg.get('solver') == 'shortlist':
        from .milkr import scalr_shortlist
        return scalr_shortlist
    if cfg.get('solver') == 'actions':
        from .milkr import scalr_actions
        return scalr_actions
    if cfg.get('solver') == 'persistence':
        from .milkr import scalr_persistence
        return scalr_persistence
    if cfg.get('solver') == 'gain':
        from .milkr import scalr_gain
        return scalr_gain
    if cfg.get('solver') == 'counter':
        from .milkr import scalr_counter
        return scalr_counter
    if cfg.get('solver') == 'decoupled':
        from .milkr import scalr_decoupled
        return scalr_decoupled
    if cfg.get('solver') == 'centroid':
        from .milkr import scalr_centroid
        return scalr_centroid
    if cfg.get('solver') == 'stability':
        from .milkr import scalr_stability
        return scalr_stability
    if cfg.get('solver') == 'oneshot':
        from .milkr import scalr_oneshot
        return scalr_oneshot
    if cfg.get('solver') == 'complement':
        from .milkr import scalr_complement
        return scalr_complement
    if cfg.get('solver') == 'margin':
        from .milkr import scalr_margin
        return scalr_margin
    return method


def _moments(phases):
    normal = phase_orbit.ensemble_moments(phases)
    return dict(normal, **{'odd_' + k: v for k, v in phase_orbit.moments(phases[1::2]).items()})


def _descriptor(a, prefix=''):
    # Match signature_identity: each of the three signatures carries 1/6,
    # the joint identity coordinate carries 1/2. CCA zero padding is omitted.
    sig = a[prefix + 'sig_views'].reshape(-1, 3, 112)[:, :, :64]
    sig = sig / np.linalg.norm(sig, axis=2, keepdims=True) / np.sqrt(6)
    identity = a[prefix + 'z_id'][:, :64]
    identity = identity / np.linalg.norm(identity, axis=1, keepdims=True) / np.sqrt(2)
    return np.column_stack((sig.reshape(len(sig), -1), identity))


def extract(reader, bridge, iq, columns, batch, device='cuda:0'):
    payload, logits = phase_orbit.extract(reader, iq, device, batch=batch, aggregate=_moments,
            phase_eighths=True, return_phase_logits=True, all_phase_logits=True, fast_transfer=True)
    odd = {name[4:]: payload.pop(name) for name in list(payload) if name.startswith('odd_')}
    payload['teacher_phase_logits'] = logits[:, ::2]
    original = bridge.transform(payload, restored=False, old_columns=columns)
    alternate = bridge.encoders[0].transform(odd, restored=False)
    x = np.stack((_descriptor(original, 'C4_'), _descriptor(alternate), _descriptor(original)), axis=1)
    p = .5 * (original['teacher_probs'] + probabilities(logits[:, 1::2], columns))
    require(np.isfinite(x).all() and p.shape == (len(iq), 6), 'Invalid eight-phase features')
    return original, x, p


def expected(cfg, rx):
    return {(k, n, a, 'S0Q0', cfg['receivers'][rx][str(k)][i])
            for k in cfg['shots'] for i, n in enumerate([0] + cfg['sessions'])
            for a in solver(cfg).arms(k, n)}


def train(cfg, rt, rx, cap, models, out):
    reader, bridge, rule = models
    states, queries, specs, fits = {}, {}, {}, []
    old = None
    for k in cfg['shots']:
        previous = None
        for n, sid in zip([0] + cfg['sessions'], cfg['receivers'][rx][str(k)], strict=True):
            task = load_task(cap, sid, stage='C' if n else 'B')
            spec = task['split']
            classes = spec['registered_classes']
            if old is None:
                old = classes[:6]
                columns = head_columns(read(rt['source_contract'])['classes'], old)
            require(spec['new_count'] == n and spec['k'] == k and classes[:6] == old
                    and len(set(classes)) == len(classes), 'Wrong registration stage')
            cut = 0
            if previous is not None:
                cut = len(previous['support_indices'])
                require(classes[:cut // k] == previous['registered_classes']
                        and spec['support_indices'][:cut] == previous['support_indices'],
                        'Registration changed previous support or identity mapping')
            specs[k, n] = spec
            queries[k, n] = split_rows(cap, spec)
            start = perf_counter()
            feature_fn = getattr(solver(cfg), 'extract', extract)
            inputs = feature_fn(reader, bridge, task['support_x'][cut:], columns, k)
            mapped = perf_counter()
            parent = states[k, previous['new_count']] if previous is not None else None
            state = solver(cfg).fit(*inputs, task['support_y'][cut:], task['support_ids'][cut:],
                               rule, parent, states.get((k, 0)))
            elapsed = perf_counter() - mapped
            states[k, n] = state
            calibration = []
            for c in getattr(state, 'calibrators', ()):
                calibration.append(dict(old=c.old.tolist(), new=c.new.tolist() if n else None,
                    boundary=c.boundary.tolist() if n else None, scale=c.scale))
            if cfg.get('solver') in ('oneshot', 'stability', 'centroid', 'decoupled', 'counter',
                                      'gain', 'persistence', 'actions', 'shortlist', 'risk', 'dual'):
                physical_rows, tau = len(state.source.y), state.source.experts[0].tau
            else:
                geometry = state.heads if cfg.get('solver') == 'complement' else state.phase
                physical_rows, tau = len(geometry.x), geometry.tau
            fits.append(dict(k=k, n=n, support=0, split_id=sid, added=len(inputs[1]),
                    physical_rows=physical_rows, feature_seconds=mapped-start, fit_seconds=elapsed,
                    state_bytes=array_bytes(state), reference=getattr(state, 'reference', state).audit,
                    tau=tau, calibration=calibration, arms=solver(cfg).arms(k, n), query_fit=False))
            previous = spec
            print('SUPPORT_TRAINED', rx, k, n, len(inputs[1]), round(elapsed, 3), flush=True)
    write(out / 'fits.json', fits)
    return states, queries, specs, columns


def predict(cfg, rt, root, rx, models):
    capsule = pilot._capsule(cfg, rx)
    cap = Path(rt['data_root']) / capsule
    m = read(cap / 'manifest.json')
    require(m['receiver'] == rx and m['capsule_id'] ==
            Path(rt['data_root']).name + ':' + cfg['episode'].replace('/', ':') + ':' + rx,
            'Wrong capsule identity')
    out = root / rx / 'predictions'
    out.mkdir(parents=True, exist_ok=False)
    states, queries, specs, columns = train(cfg, rt, rx, cap, models, out)
    union = queries[min(cfg['shots']), max(cfg['sessions'])]
    bank = np.load(cap / 'received.npy', mmap_mode='r')
    pos = np.full(len(bank), -1, np.int64)
    pos[union] = np.arange(len(union))
    require(all((pos[q] >= 0).all() for q in queries.values()), 'Unexpected nonnested complement')
    size = rt['decision_batch']
    start = perf_counter()
    feature_fn = getattr(solver(cfg), 'extract', extract)
    features, x, p = feature_fn(models[0], models[1], bank[union], columns, rt['batch_size'])
    mapped = perf_counter()
    rows = []
    for (k, n), state in states.items():
        spec = specs[k, n]
        indices = queries[k, n]
        which = pos[indices]
        arms = solver(cfg).arms(k, n)
        predictions = {a: np.empty((len(indices), 2), np.int16) for a in arms}
        if cfg.get('solver') in ('risk','dual') and n:
            new_winner = np.empty(len(indices), np.int16)
            order = np.array(sorted(range(6,6+n), key=spec['registered_classes'].__getitem__))
        valid_prob = np.empty(len(indices)) if cfg.get('solver')=='dual' and n else None
        candidates = (np.empty((len(indices),12),np.int16)
                      if cfg.get('solver')=='shortlist' and n else None)
        for i in range(0, len(which), size):
            take = which[i:i+size]
            if valid_prob is not None:
                values, valid_prob[i:i+size] = state.decisions(subset(features,take))
            elif candidates is None:
                values = state.evaluate(subset(features, take), x[take], p[take])
            else:
                values, candidates[i:i+size] = state.decisions(subset(features,take))
            require(set(values) == set(arms), 'Unexpected ablation')
            if cfg.get('solver') in ('risk','dual') and n:
                new_winner[i:i+size] = order[values['parallel'][:,order].argmax(1)]
            for name, score in values.items():
                predictions[name][i:i+size] = np.column_stack(_decisions(score, spec['registered_classes']))
        for name, array in predictions.items():
            path = f'{name}-K{k}-N{n}-S0Q0.npz'
            extra = dict(candidates=candidates) if candidates is not None and name=='parallel' else {}
            if cfg.get('solver') in ('risk','dual') and name=='parallel':
                extra['new_restricted_indices'] = new_winner
                if valid_prob is not None:
                    extra['winner_validity'] = valid_prob
            np.savez_compressed(out / path, query_indices=indices, predicted_indices=array[:, 0],
                                old_restricted_indices=array[:, 1], **extra)
            rows.append(dict(arm=name, k=k, new_count=n, stage='C' if n else 'B', input_path='S0Q0',
                    split_id=spec['split_id'], registered_classes=spec['registered_classes'],
                    prediction=path, query_count=len(indices)))
        print('PREDICTED', rx, k, n, len(indices), len(arms), flush=True)
    require(len(rows) == len(expected(cfg, rx)) and pilot._keys(rows) == expected(cfg, rx),
            'Incomplete prediction matrix')
    write(out / 'predictions.json', dict(capsule=capsule, capsule_id=m['capsule_id'],
                                        model_seed=cfg['seed'], rows=rows))
    write(out / 'complete.json', dict(status='PREDICTIONS_COMPLETE', rows=len(rows),
          capsule_id=m['capsule_id'], truth_read=False, query_fit=False, features_s=mapped-start,
          decision_and_write_s=perf_counter()-mapped))


def run(config=CONFIG):
    import torch
    cfg, rt, root = pilot.runtime(config)
    root.mkdir(exist_ok=False)
    models = pilot._freeze(cfg, rt)
    probe = np.random.default_rng(0).normal(size=(2, 2, 256)).astype(np.float32)
    extract(models[0], models[1], probe, list(range(6)), 2)
    print('ORBIT_SMOKE_PASS', flush=True)
    before = [a.clone() for a in models[0].state_dict().values()]
    for rx in cfg['receivers']:
        predict(cfg, rt, root, rx, models)
    require(all(torch.equal(a, b) for a, b in zip(models[0].state_dict().values(), before)),
            'Frozen F state changed')
    write(root / 'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED',
          receivers=list(cfg['receivers']), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
          F_updates=0, G_loaded=False, G_calls=0, query_fit=False, truth_read=False))
    print('ALL_PREDICTIONS_FIXED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['predict', 'score', 'launch'])
    parser.add_argument('--margin', action='store_true')
    args = parser.parse_args()
    action = args.action
    config = MARGIN if args.margin else CONFIG
    if action == 'launch':
        for step in ('predict', 'score'):
            subprocess.run([sys.executable, '-u', '-m', __spec__.name, step]
                           + (['--margin'] if args.margin else []), check=True)
    elif action == 'predict':
        run(config)
    else:
        pilot.score(config, matrix=expected)
