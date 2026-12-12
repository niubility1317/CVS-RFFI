"""One frozen source, two matched receiver episodes, all predictions before scoring."""
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from .io import read, require, write
from .episodic_experiment import split_rows
from .episodic_io import load_task
from .milkr.prior_fusion import head_columns
from .milkr.scalr_incremental import fit_B, preserve_old

CONFIG = 'configs/pamf_phase2_scalr_incremental_20261213.json'
CONSTRAINED = 'configs/pamf_phase2_scalr_constrained_20261213.json'


def runtime(config):
    cfg = read(config)
    require(cfg['input_path'] == 'S0Q0', 'Only unprocessed received support and query')
    home = Path.cwd().parents[1]
    old = read(home / 'releases' / (cfg['parent'] + '-release') / 'runtime.json')
    require(old['code_commit'] == cfg['parent_commit'] and old['arm'] == 'R42'
            and cfg['seed'] in old['model_seeds'], 'Wrong frozen parent')
    root = home / 'runs' / cfg['run_id']
    return cfg, dict(old, model_seeds=[cfg['seed']], run_id=cfg['run_id'],
                     run_root=str(root), release_root=str(Path.cwd())), root


def _capsule(cfg, rx):
    return 'capsules/' + cfg['episode'] + '/' + rx


def _arms(cfg, n):
    if cfg.get('constrained'):
        return ('balanced', 'bounded', 'bounded_protected') if n else ()
    return ('source_geometry', 'joint', 'protected') if n else ('source_geometry', 'joint')


def expected(cfg, rx):
    return {(k, n, arm, 'S0Q0', cfg['receivers'][rx][str(k)][i])
            for k in cfg['shots'] for i, n in enumerate([0] + cfg['sessions'])
            for arm in _arms(cfg, n)}


def _keys(rows):
    return {(r['k'], r['new_count'], r['arm'], r['input_path'], r['split_id']) for r in rows}


def _map(reader, bridge, iq, columns, batch):
    from .r42_suite_worker import orbit_features
    features, _ = orbit_features(reader, iq, 'cuda:0', batch, True)
    return bridge.transform(features, restored=False, old_columns=columns)


def _freeze(cfg, rt):
    import torch
    from .io import activate
    from .trisig_source import load
    from .teacher_features import AdaptiveResidualBridge
    src = Path(rt['project']) / 'runs' / cfg['parent'] / 'sources' / f"s{cfg['seed']}"
    done, sel = read(src / 'suite_source_complete.json'), read(src / 'source_selection.json')
    require(done['status'] == 'R42_SOURCE_READY' and done['model_seed'] == cfg['seed']
            and sel['status'] == 'SOURCE_FROZEN' and sel['target_eligible']
            and all(sel[key] == 0 for key in ('target_reads', 'query_reads', 'U_truth_reads',
                                              'F_updates', 'G_updates', 'source_new_optimizer_updates')),
            'Wrong source-only encoder or model seed')
    activate(rt)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = load(rt, cfg['seed'], 'cuda:0')['reader']
    bridge = AdaptiveResidualBridge.load(src / 'source_orbit_cca.npz')
    # Real frozen checkpoint, deterministic synthetic probe, no source replay or query.
    probe = np.random.default_rng(0).normal(size=(2, 2, 256)).astype(np.float32)
    f = _map(reader, bridge, probe, list(range(6)), 2)
    require(f['teacher_probs'].shape == (2, 6) and all(np.isfinite(a).all() for a in f.values()),
            'Nonfinite real-checkpoint probe')
    print('NO_QUERY_SMOKE_PASS', cfg['seed'], flush=True)
    return reader, bridge, sel['K1_rule']


def _fit(cfg, rt, rx, cap, models, out):
    from .r42_suite_worker import array_bytes
    reader, bridge, rule = models
    states, queries, specs, fits = {}, {}, {}, []
    old = None
    for k in cfg['shots']:
        split_ids = cfg['receivers'][rx][str(k)]
        previous = None
        for n, sid in zip([0] + cfg['sessions'], split_ids, strict=True):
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
            f = _map(reader, bridge, task['support_x'][cut:], columns, k)
            mapped = perf_counter()
            args = (f, task['support_y'][cut:], task['support_ids'][cut:])
            if n:
                state = states[k, previous['new_count']].append(*args)
                if cfg.get('constrained'):
                    from .milkr.scalr_constrained import adapt
                    state = adapt(state, states[k, 0])
            else:
                state = fit_B(*args, fixed=rule)
            states[k, n] = state
            elapsed = perf_counter() - mapped
            fits.append(dict(k=k, n=n, support=0, split_id=sid, new_physical_rows=len(args[1]),
                             feature_seconds=mapped-start, fit_seconds=elapsed,
                             state_bytes=array_bytes((states[k, 0], state)), audit=state.audit))
            previous = spec
            print('FROZEN', rx, k, n, flush=True)
    write(out / 'fits.json', fits)
    return states, queries, specs, columns


def _predict(cfg, rt, root, rx, models):
    from .r42_suite_worker import _decisions, subset
    capsule = _capsule(cfg, rx)
    cap = Path(rt['data_root']) / capsule
    manifest = read(cap / 'manifest.json')
    require(manifest['receiver'] == rx and manifest['capsule_id'] ==
            Path(rt['data_root']).name + ':' + cfg['episode'].replace('/', ':') + ':' + rx,
            'Wrong capsule identity')
    out = root / rx / 'predictions'
    out.mkdir(parents=True, exist_ok=False)
    states, queries, specs, columns = _fit(cfg, rt, rx, cap, models, out)
    # The largest authorized query complement contains every requested query.
    # Only feature extraction is shared. No embeddings leave this process.
    union = queries[min(cfg['shots']), max(cfg['sessions'])]
    bank = np.load(cap / 'received.npy', mmap_mode='r')
    pos = np.full(len(bank), -1, np.int64)
    pos[union] = np.arange(len(union))
    require(all((pos[q] >= 0).all() for q in queries.values()), 'Unexpected nonnested complement')
    rows, old_reference = [], {}
    reader, bridge, _ = models
    start = perf_counter()
    features = _map(reader, bridge, bank[union], columns, rt['batch_size'])
    mapped = perf_counter()
    for (k, n), state in states.items():
        indices = queries[k, n]
        # C evaluates the frozen B function on each candidate as part of its
        # all-class score. Only the old complement is emitted as a B prediction.
        which = pos[indices if n else queries[k, max(cfg['sessions'])]]
        size = rt['decision_batch']
        batches = (subset(features, which[j:j+size]) for j in range(0, len(which), size))
        if n and cfg.get('constrained'):
            from .milkr.scalr_constrained import evaluate
            parts = [evaluate(state, batch) for batch in batches]
            joint, control = [np.concatenate([p[i] for p in parts]) for i in (0, 1)]
        else:
            parts = [state.evaluate(batch) for batch in batches]
            joint, control = [np.concatenate([p[i][0] for p in parts]) for i in (0, 1)]
        if n:
            protected = preserve_old(joint, old_reference[k][which])
            if cfg.get('constrained'):
                values = dict(bounded=joint, balanced=control, bounded_protected=protected)
            else:
                values = dict(joint=joint, source_geometry=control, protected=protected)
        else:
            b = np.full((len(union), 6), np.nan)
            b[which] = joint
            old_reference[k] = b
            if cfg.get('constrained'):
                continue  # B is unchanged. Reuse its paired scores only in offline analysis.
            local = np.full(len(union), -1, np.int64)
            local[which] = np.arange(len(which))
            keep = local[pos[indices]]
            require((keep >= 0).all(), 'B query missing from C complement')
            values = dict(joint=joint[keep], source_geometry=control[keep])
        for arm, matrix in values.items():
            name = f'{arm}-K{k}-N{n}-S0Q0.npz'
            spec = specs[k, n]
            pred, restricted = _decisions(matrix, spec['registered_classes'])
            np.savez_compressed(out / name, query_indices=indices, predicted_indices=pred.astype(np.int16),
                                old_restricted_indices=restricted.astype(np.int16))
            rows.append(dict(arm=arm, k=k, new_count=n, stage='C' if n else 'B',
                             input_path='S0Q0', split_id=spec['split_id'],
                             registered_classes=spec['registered_classes'], prediction=name,
                             query_count=len(indices)))
        print('PREDICTED', rx, k, n, 'S0Q0', len(indices), flush=True)
    timing = dict(query_path=0, shared_features_seconds=mapped-start,
                  all_heads_and_output_seconds=perf_counter()-mapped)
    require(len(rows) == len(expected(cfg, rx)) and _keys(rows) == expected(cfg, rx),
            'Incomplete prediction matrix')
    write(out / 'predictions.json', dict(capsule=capsule, capsule_id=manifest['capsule_id'],
                                        model_seed=cfg['seed'], rows=rows))
    write(out / 'complete.json', dict(status='PREDICTIONS_COMPLETE', rows=len(rows),
                                     capsule_id=manifest['capsule_id'], truth_read=False,
                                     query_fit=False, query_times=timing))


def run(config=CONFIG):
    import torch
    cfg, rt, root = runtime(config)
    root.mkdir(exist_ok=False)
    models = _freeze(cfg, rt)
    before = [a.clone() for a in models[0].state_dict().values()]
    for rx in cfg['receivers']:
        _predict(cfg, rt, root, rx, models)
    require(all(torch.equal(a, b) for a, b in zip(models[0].state_dict().values(), before)),
            'Frozen F state changed')
    write(root / 'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED',
          receivers=list(cfg['receivers']), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
          F_updates=0, G_loaded=False, G_calls=0, query_fit=False, truth_read=False))
    print('ALL_PREDICTIONS_FIXED', flush=True)


def score(config=CONFIG, matrix=expected):
    from .episodic_score import run as score_one
    cfg, rt, root = runtime(config)
    require(read(root / 'predictions_complete.json')['status'] == 'ALL_PREDICTIONS_FIXED',
            'Scoring requires all predictions')
    for rx in cfg['receivers']:
        pred = root / rx / 'predictions'
        index, done = read(pred / 'predictions.json'), read(pred / 'complete.json')
        require(index['capsule'] == _capsule(cfg, rx) and index['model_seed'] == cfg['seed']
                and len(index['rows']) == done['rows'] == len(matrix(cfg, rx))
                and done['status'] == 'PREDICTIONS_COMPLETE' and done['truth_read'] is False
                and done['query_fit'] is False and _keys(index['rows']) == matrix(cfg, rx)
                and all((pred / r['prediction']).is_file() for r in index['rows']), 'Incomplete pilot')
    for rx in cfg['receivers']:
        score_one(rt, dict(prediction=root / rx / 'predictions', output=root / rx / 'scores'))
    print('SCORED_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['predict', 'score', 'launch'])
    parser.add_argument('--constrained', action='store_true')
    args = parser.parse_args()
    action = args.action
    config = CONSTRAINED if args.constrained else CONFIG
    if action == 'launch':
        for step in ('predict', 'score'):
            subprocess.run([sys.executable, '-u', '-m', __spec__.name, step]
                           + (['--constrained'] if args.constrained else []), check=True)
    elif action == 'predict':
        run(config)
    else:
        score(config)
