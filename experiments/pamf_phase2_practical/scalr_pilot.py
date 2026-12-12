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
from .milkr.prior_fusion import fuse, head_columns
from .milkr.scalr_incremental import fit_B, preserve_old

CONFIG = 'configs/pamf_phase2_scalr_incremental_20261213.json'


def runtime():
    cfg = read(CONFIG)
    home = Path.cwd().parents[1]
    old = read(home / 'releases' / (cfg['parent'] + '-release') / 'runtime.json')
    require(old['code_commit'] == cfg['parent_commit'] and old['arm'] == 'R42'
            and cfg['seed'] in old['model_seeds'], 'Wrong frozen parent')
    root = home / 'runs' / cfg['run_id']
    return cfg, dict(old, model_seeds=[cfg['seed']], run_id=cfg['run_id'],
                     run_root=str(root), release_root=str(Path.cwd())), root


def _capsule(cfg, rx):
    return 'capsules/' + cfg['episode'] + '/' + rx


def _arms(n):
    return ('source_geometry', 'joint', 'protected') if n else ('source_geometry', 'joint')


def expected(cfg, rx):
    return {(k, n, arm, f'S{s}Q{q}', cfg['receivers'][rx][str(k)][i])
            for k in cfg['shots'] for i, n in enumerate([0] + cfg['sessions'])
            for arm in _arms(n) for s in (0, 1) for q in (0, 1, 2)}


def _keys(rows):
    return {(r['k'], r['new_count'], r['arm'], r['input_path'], r['split_id']) for r in rows}


def _map(reader, engine, bridge, iq, restored, columns, batch):
    from .r42_suite_worker import _restore, orbit_features
    if restored:
        iq = _restore(engine, iq, 'cuda:0', batch, True)
    features, _ = orbit_features(reader, iq, 'cuda:0', batch, True)
    return bridge.transform(features, restored=bool(restored), old_columns=columns)


def _freeze(cfg, rt):
    from .r42_suite_worker import initialize, AdaptiveResidualBridge
    src = Path(rt['project']) / 'runs' / cfg['parent'] / 'sources' / f"s{cfg['seed']}"
    done, sel = read(src / 'suite_source_complete.json'), read(src / 'source_selection.json')
    require(done['status'] == 'R42_SOURCE_READY' and done['model_seed'] == cfg['seed']
            and sel['status'] == 'SOURCE_FROZEN' and sel['target_eligible']
            and all(sel[key] == 0 for key in ('target_reads', 'query_reads', 'U_truth_reads',
                                              'F_updates', 'G_updates', 'source_new_optimizer_updates')),
            'Wrong source-only encoder or model seed')
    reader, engine = initialize(rt)
    bridge = AdaptiveResidualBridge.load(src / 'source_orbit_cca.npz')
    # Real frozen checkpoint, deterministic synthetic probe, no source replay or query.
    probe = np.random.default_rng(0).normal(size=(2, 2, 256)).astype(np.float32)
    for restored in (0, 1):
        f = _map(reader, engine, bridge, probe, restored, list(range(6)), 2)
        require(f['teacher_probs'].shape == (2, 6) and all(np.isfinite(a).all() for a in f.values()),
                'Nonfinite real-checkpoint probe')
    print('NO_QUERY_SMOKE_PASS', cfg['seed'], flush=True)
    return reader, engine, bridge, sel['K1_rule']


def _fit(cfg, rt, rx, cap, models, out):
    from .r42_suite_worker import array_bytes
    reader, engine, bridge, rule = models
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
            for s in (0, 1):
                start = perf_counter()
                f = _map(reader, engine, bridge, task['support_x'][cut:], s, columns, k)
                mapped = perf_counter()
                args = (f, task['support_y'][cut:], task['support_ids'][cut:])
                if n:
                    state = states[k, previous['new_count'], s].append(*args)
                else:
                    state = fit_B(*args, fixed=rule)
                states[k, n, s] = state
                elapsed = perf_counter() - mapped
                fits.append(dict(k=k, n=n, support=s, split_id=sid, new_physical_rows=len(args[1]),
                                 feature_seconds=mapped-start, fit_seconds=elapsed,
                                 state_bytes=array_bytes((states[k, 0, s], state)), audit=state.audit))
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
    rows, raw, timing = [], {}, []
    old_reference = {}
    reader, engine, bridge, _ = models
    for q in (0, 1):
        start = perf_counter()
        features = _map(reader, engine, bridge, bank[union], q, columns, rt['batch_size'])
        mapped = perf_counter()
        for (k, n, s), state in states.items():
            indices = queries[k, n]
            # C needs the frozen B function on *every* candidate, including
            # future-class observations. Only the B complement is emitted as B.
            which = pos[indices if n else queries[k, max(cfg['sessions'])]]
            size = rt['decision_batch']
            parts = [state.evaluate(subset(features, which[j:j+size])) for j in range(0, len(which), size)]
            joint, control = [tuple(np.concatenate([p[i][a] for p in parts]) for a in range(2))
                              for i in (0, 1)]
            pair = (joint, control)
            scores = {q: [v[0] for v in pair]}
            if q == 0:
                raw[k, n, s] = pair
            else:
                scores[2] = [fuse(v0, v1)[0] for v0, v1 in zip(raw.pop((k, n, s)), pair)]
            for path, (u, control_score) in scores.items():
                if n:
                    values = dict(joint=u, source_geometry=control_score,
                                  protected=preserve_old(u, old_reference[k, s, path][which]))
                else:
                    b = np.full((len(union), 6), np.nan)
                    b[which] = u
                    old_reference[k, s, path] = b
                    local = np.full(len(union), -1, np.int64)
                    local[which] = np.arange(len(which))
                    keep = local[pos[indices]]
                    require((keep >= 0).all(), 'B query missing from C complement')
                    values = dict(joint=u[keep], source_geometry=control_score[keep])
                for arm, matrix in values.items():
                    name = f'{arm}-K{k}-N{n}-S{s}Q{path}.npz'
                    spec = specs[k, n]
                    pred, restricted = _decisions(matrix, spec['registered_classes'])
                    np.savez_compressed(out / name, query_indices=indices, predicted_indices=pred.astype(np.int16),
                                        old_restricted_indices=restricted.astype(np.int16))
                    rows.append(dict(arm=arm, k=k, new_count=n, stage='C' if n else 'B',
                                     input_path=f'S{s}Q{path}', split_id=spec['split_id'],
                                     registered_classes=spec['registered_classes'], prediction=name,
                                     query_count=len(indices)))
            print('PREDICTED', rx, k, n, s, q, len(indices), flush=True)
        timing.append(dict(query_path=q, shared_features_seconds=mapped-start,
                           all_heads_and_output_seconds=perf_counter()-mapped))
        del features
    require(not raw and len(rows) == len(expected(cfg, rx)) and _keys(rows) == expected(cfg, rx),
            'Incomplete prediction matrix')
    write(out / 'predictions.json', dict(capsule=capsule, capsule_id=manifest['capsule_id'],
                                        model_seed=cfg['seed'], rows=rows))
    write(out / 'complete.json', dict(status='PREDICTIONS_COMPLETE', rows=len(rows),
                                     capsule_id=manifest['capsule_id'], truth_read=False,
                                     query_fit=False, query_times=timing))


def run():
    import torch
    cfg, rt, root = runtime()
    root.mkdir(exist_ok=False)
    models = _freeze(cfg, rt)
    nets = [models[0], models[1].pipeline.model]
    before = [[a.clone() for a in m.state_dict().values()] for m in nets]
    for rx in cfg['receivers']:
        _predict(cfg, rt, root, rx, models)
    require(all(torch.equal(a, b) for net, saved in zip(nets, before)
                for a, b in zip(net.state_dict().values(), saved)), 'Frozen F/G state changed')
    write(root / 'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED',
          receivers=list(cfg['receivers']), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
          F_updates=0, G_updates=0, query_fit=False, truth_read=False))
    print('ALL_PREDICTIONS_FIXED', flush=True)


def score():
    from .episodic_score import run as score_one
    cfg, rt, root = runtime()
    require(read(root / 'predictions_complete.json')['status'] == 'ALL_PREDICTIONS_FIXED',
            'Scoring requires all predictions')
    for rx in cfg['receivers']:
        pred = root / rx / 'predictions'
        index, done = read(pred / 'predictions.json'), read(pred / 'complete.json')
        require(index['capsule'] == _capsule(cfg, rx) and index['model_seed'] == cfg['seed']
                and len(index['rows']) == done['rows'] == len(expected(cfg, rx))
                and done['status'] == 'PREDICTIONS_COMPLETE' and done['truth_read'] is False
                and done['query_fit'] is False and _keys(index['rows']) == expected(cfg, rx)
                and all((pred / r['prediction']).is_file() for r in index['rows']), 'Incomplete pilot')
    for rx in cfg['receivers']:
        score_one(rt, dict(prediction=root / rx / 'predictions', output=root / rx / 'scores'))
    print('SCORED_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['predict', 'score', 'launch'])
    action = parser.parse_args().action
    if action == 'launch':
        for step in ('predict', 'score'):
            subprocess.run([sys.executable, '-u', '-m', __spec__.name, step], check=True)
    elif action == 'predict':
        run()
    else:
        score()
