"""Full fixed-population, frozen DURA component comparison with truth-last scoring."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

RUN = '20261204-phase1-dura-full-cohort-m3-r01'
PAPER = '20261027-phase1-pamf-paper-completion-m119-r03'
SEEDS = (2026092701, 2026092702, 2026092703)
TASKS = ('cross_rx', 'cross_both')
COUNTS = {'cross_rx': 126000, 'cross_both': 42000}
VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
READOUTS = ('raw', 'coarse', 'one_stage', 'trained_single', 'DURA-LU')


def original_row(seed):
    return f'main_split-factorial-ssl-full-permuted-s{seed}'


def reject_truth(value):
    if isinstance(value, dict):
        if {'truth', 'target_truth', 'labels', 'label'} & set(value):
            raise ValueError('predictor rejects truth')
        for item in value.values():
            reject_truth(item)
    elif isinstance(value, list):
        for item in value:
            reject_truth(item)


def eligible_gpus(gpus, processes, active, choices, min_free):
    result = []
    for index, uuid, free in gpus:
        occupied = {pid for process_uuid, pid in processes if process_uuid == uuid}
        if index in choices and index not in active and free >= min_free and len(occupied) < 2:
            result.append(index)
    return [index for index in choices if index in result]


def validate_previous(meta, archive, ids, seed):
    if (meta.get('status') != 'ALL_PREDICTIONS_COMPLETE' or meta.get('run_id') != PAPER
            or meta.get('row_id') != original_row(seed) or meta.get('truth_read') is not False
            or meta.get('query_fit') is not False or meta.get('views') != list(VIEWS)
            or not {'raw', 'DURA-LU'}.issubset(meta.get('readouts', []))):
        raise ValueError('previous prediction identity or completion differs')
    if 'ids' not in archive or not np.array_equal(archive['ids'], ids):
        raise ValueError('previous physical IDs or order differ')
    result = {}
    for route in ('raw', 'DURA-LU'):
        for view in VIEWS:
            key = route + '__' + view
            if key not in archive:
                raise ValueError('previous prediction view missing')
            values = np.asarray(archive[key])
            if values.shape != ids.shape or values.dtype.kind not in 'iu' or np.any(values < 0) or np.any(values >= 6):
                raise ValueError('previous prediction decisions invalid')
            result[key] = values.copy()
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def models(c):
    reject_truth(c)
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.cric_dura_comparison.frozen_inference import load_G
    from experiments.pamf_paper_completion.model import load_reader
    contract = _read(c['source_contract'])
    reader, _ = load_reader(c['source_output'], contract, c['paper_row'], 'cuda:0')
    g = load_G(c['g'], contract, 'cuda:0')
    single = load_G(c['single'], contract, 'cuda:0')
    return reader, g, single


def transformed(g, single, x):
    from experiments.pamf_r65_four_route.stage_polyphase import _stages
    return {'coarse': g.frozen.coarse(x),
            'one_stage': _stages(g.prior[:1], x, g.estimate_context(x))[0][0],
            'trained_single': single(x)}


def logits(reader, value):
    import torch
    result = reader.classify_features(reader.features(value))
    if result.shape != (len(value), 6) or not bool(torch.isfinite(result).all()):
        raise FloatingPointError('invalid frozen identification output')
    return result


def smoke(c):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    reader, g, single = models(c)
    x = tensor(np.asarray(np.load(c['source_smoke'], mmap_mode='r', allow_pickle=False)[:4], dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        logits(reader, x)
        for name, value in transformed(g, single, x).items():
            if value.shape != x.shape or not bool(torch.isfinite(value).all()):
                raise FloatingPointError(f'invalid source smoke route {name}')
            logits(reader, value)
    _write(c['smoke_output'], {'status': 'PASS', 'source_count': len(x), 'target_reads': 0})
    print('REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS', flush=True)


def predict(c):
    import torch
    from experiments.cric_dura_comparison.evaluation import handle
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_channel_pl.restored_source import snapshot, unchanged
    reader, g, single = models(c)
    frozen = [snapshot(m) for m in (reader, g, single)]
    root = Path(c['output_root'])
    root.mkdir(parents=True, exist_ok=False)
    old_root = Path(c['previous_predictions'])
    meta = _read(old_root / 'complete.json')
    classes = _read(c['source_contract'])['classes']
    completed = {}
    for task in TASKS:
        manifest, ids, positions = handle(c['tests'][task]['views_root'], classes)
        if len(ids) != COUNTS[task]:
            raise ValueError('unexpected complete target population')
        with np.load(old_root / task / 'predictions.npz', allow_pickle=False) as archive:
            values = validate_previous(meta, archive, ids, c['model_seed'])
        for view in VIEWS:
            path = manifest['clean_ref'] if view == 'clean' else str(
                Path(manifest.get('observations_root', c['tests'][task]['views_root'])) / (view + '.npy'))
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if (array.ndim != 3 or array.shape[1:] != (2, 256)
                    or (positions is None and len(array) != len(ids))
                    or (positions is not None and (positions.min() < 0 or positions.max() >= len(array)))):
                raise ValueError('invalid received IQ shape')
            outputs = {k: [] for k in ('coarse', 'one_stage', 'trained_single')}
            with torch.inference_mode():
                for start in range(0, len(ids), 128):
                    index = slice(start, start + 128) if positions is None else positions[start:start + 128]
                    x = tensor(np.ascontiguousarray(array[index], dtype=np.float32), 'cuda:0')
                    for name, restored in transformed(g, single, x).items():
                        if restored.shape != x.shape or not bool(torch.isfinite(restored).all()):
                            raise FloatingPointError('invalid restored IQ')
                        outputs[name].extend(logits(reader, restored).argmax(1).cpu().tolist())
            for name, decisions in outputs.items():
                values[name + '__' + view] = np.asarray(decisions, dtype=np.int64)
            print('FULL_COHORT_PREDICTED', c['model_seed'], task, view, len(ids), flush=True)
        folder = root / task
        folder.mkdir()
        np.savez(folder / 'predictions.npz', ids=ids, **values)
        completed[task] = {'count': len(ids), 'views': list(VIEWS), 'readouts': list(READOUTS)}
    if any(not unchanged(m, state) for m, state in zip((reader, g, single), frozen)):
        raise ValueError('frozen model state changed')
    _write(root / 'complete.json', dict(status='ALL_PREDICTIONS_COMPLETE', run_id=RUN, row_id=c['row_id'],
        tests=completed, views=list(VIEWS), readouts=list(READOUTS), truth_read=False, query_fit=False))


def score(c):
    if set(c) & {'source_contract', 'source_output', 'source_smoke', 'g', 'single', 'frozen_sources'}:
        raise ValueError('truth scorer must not receive model or source inputs')
    from experiments.cric_dura_comparison import evaluation
    evaluation.tasks = lambda _: list(TASKS)
    evaluation.score(c)


def prepare(rt, root):
    context = _read(rt['context'])
    h = context['handles']['F0']
    sources = _read(Path(rt['project']) / 'runs' / PAPER / 'sources.json')
    g = context['caches']['F0']['LU']['G']
    if g['kind'] != 'original_F0_LU' or g['roles'] != 'LU':
        raise ValueError('paper DURA source identity differs')
    single = {'kind': 'G_ablation', 'arm': 'coarse_only', 'checkpoint': str(
        Path(rt['project']) / 'runs/20261021-phase1-T1-DURA-G-ablation-m21-r01/coarse_only-s2026092701/source/final.pt')}
    jobs = []
    for seed in SEEDS:
        row = original_row(seed)
        old = sources[row]
        old_predictions = Path(rt['project']) / 'runs' / PAPER / 'readouts' / row / 'predictions'
        if old['row']['model_seed'] != seed or old['row']['method'] != 'ssl' or not old['row']['permuted']:
            raise ValueError('paper F identity differs')
        out = root / 'readouts' / str(seed)
        pred = dict(run_id=RUN, row_id=f's{seed}', model_seed=seed, paper_row=old['row'],
            source_contract=h['source_contract'], source_output=old['source_output'],
            source_smoke=str(Path(h['source_cache']) / 'L_s_x.npy'), frozen_sources=context['runtime']['frozen_sources'],
            g=g, single=single, tests={k: {'views_root': h['tests'][k]['views_root']} for k in TASKS},
            previous_predictions=str(old_predictions), output_root=str(out / 'predictions'),
            smoke_output=str(root / 'smoke.json'))
        reject_truth(pred)
        sc = dict(run_id=RUN, row_id=f's{seed}', model_seed=seed, protocol_id='F0',
            classes=h['classes'], source_days=[1, 2, 3], tests={k:h['tests'][k] for k in TASKS},
            views=list(VIEWS), readouts=list(READOUTS), prediction_output=pred['output_root'],
            output_root=str(out / 'scores'))
        _write(root / f'predict-{seed}.json', pred)
        _write(root / f'score-{seed}.json', sc)
        jobs.append(seed)
    return jobs


def summarize(root):
    rows = []
    for seed in SEEDS:
        result = _read(root / 'readouts' / str(seed) / 'scores' / 'scores.json')
        if not result['truth_last'] or not result['target_feedback_forbidden']:
            raise ValueError('independent scoring incomplete')
        rows.extend(dict(seed=seed, **r) for r in result['results'] if r['dimension'] == 'overall')
    summary = []
    for task in TASKS:
        for route in READOUTS:
            for view in (*VIEWS, 'six_practical_mean'):
                per_seed = []
                for seed in SEEDS:
                    matches = [r['accuracy'] * 100 for r in rows if r['seed'] == seed and r['test'] == task
                               and r['readout'] == route and (r['view'] == view if view != 'six_practical_mean' else r['view'] in VIEWS[1:])]
                    if len(matches) != (6 if view == 'six_practical_mean' else 1):
                        raise ValueError('missing scored seed or view')
                    per_seed.append(statistics.mean(matches))
                summary.append(dict(test=task, readout=route, view=view, seeds=len(per_seed),
                                    accuracy_pct=statistics.mean(per_seed), sd_pp=statistics.stdev(per_seed)))
    with (root / 'summary.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    _write(root / 'summary.json', {'status':'ANALYZED', 'rows':summary, 'shared_restorer':True,
                                 'population_counts':COUNTS, 'model_seeds':list(SEEDS)})


def dispatch(rt):
    root = Path(rt['run_root']); root.mkdir(parents=True, exist_ok=False)
    (root / 'logs').mkdir()
    state = {'status':'PREPARING', 'pid':os.getpid(), 'code_commit':rt['code_commit'], 'jobs':{}}
    _write(root / 'pipeline_state.json', state)
    seeds = prepare(rt, root)
    active = {}

    def available():
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        gpus = [(int(a), b.strip(), int(c)) for a,b,c in (line.split(',') for line in out.splitlines())]
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
        processes = [(a.strip(), int(b)) for a,b in (line.split(',') for line in apps.splitlines())]
        own = {item['gpu']: item['pid'] for _,item in active.values() if item['gpu'] is not None}
        return eligible_gpus(gpus, processes, own, rt['allowed_gpus'], rt['min_free_mib'])

    def launch(action, seed, gpu):
        config = root / f'{"predict" if action == "smoke" else action}-{seed}.json'
        cmd = [rt['python'], '-u', '-m', 'experiments.pamf_advisor_supplements.full_cohort', action, '--config', str(config)]
        env = dict(os.environ, PYTHONPATH=rt['release_root'], CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = root / 'logs' / f'{action}-{seed}.log'
        with log.open('x') as stream:
            child = subprocess.Popen(cmd, cwd=rt['release_root'], env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        item = dict(status='RUNNING', pid=child.pid, gpu=gpu, cwd=rt['release_root'], argv=cmd, log=str(log))
        state['jobs'][f'{action}-{seed}'] = item
        _write(root / 'pipeline_state.json', state)
        return child,item

    state['status'] = 'WAITING_FOR_SMOKE_GPU'; _write(root / 'pipeline_state.json', state)
    while not available():
        time.sleep(15)
    proc,item = launch('smoke', seeds[0], available()[0])
    status = proc.wait()
    passed = status == 0 and (root / 'smoke.json').is_file() and _read(root / 'smoke.json')['status'] == 'PASS'
    item.update(status='COMPLETE' if passed else 'FAILED', exit_code=status)
    if not passed:
        state['status'] = 'FAILED_NO_QUERY_SMOKE'; _write(root / 'pipeline_state.json', state); return
    queued_pred = list(seeds); queued_score = []; failed = False
    state['status'] = 'RUNNING'; _write(root / 'pipeline_state.json', state)
    while queued_pred or queued_score or active:
        for key,(p,item) in list(active.items()):
            code = p.poll()
            if code is None: continue
            action,seed_text = key.split('-'); seed = int(seed_text)
            artifact = root / 'readouts' / seed_text / ('predictions' if action == 'predict' else 'scores') / 'complete.json'
            expected = 'ALL_PREDICTIONS_COMPLETE' if action == 'predict' else 'SCORED_COMPLETE'
            ok = code == 0 and artifact.is_file() and _read(artifact).get('status') == expected
            item.update(status='COMPLETE' if ok else 'FAILED', exit_code=code)
            del active[key]
            if not ok: failed = True
            elif action == 'predict': queued_score.append(seed)
        if not failed:
            for gpu in available():
                if not queued_pred: break
                seed = queued_pred.pop(0); active[f'predict-{seed}'] = launch('predict', seed, gpu)
            if queued_score and not any(k.startswith('score-') for k in active):
                seed = queued_score.pop(0); active[f'score-{seed}'] = launch('score', seed, None)
        state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',
                     queued_predict=queued_pred, queued_score=queued_score, updated_at=time.time())
        _write(root / 'pipeline_state.json', state)
        if failed and not active: return
        if active or queued_pred or queued_score: time.sleep(15)
    summarize(root); state['status'] = 'ANALYZED'; _write(root / 'pipeline_state.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    globals()[args.action](_read(args.config))
