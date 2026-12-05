"""One source-contract-matched DURA, evaluated with all three PAMF seeds."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import os
import shutil
import statistics
import subprocess
import time

import numpy as np

from . import full_cohort as base
from . import independent_receiver as resources
from . import plan as advisor_plan
from . import three_seed_matrix as matrix
from .recovery import PREDICT_FREE_MIB, TRAIN_FREE_MIB

RUN = '20261205-phase1-advisor-contract-dura-f3-r01'
MODULE = 'experiments.pamf_advisor_supplements.contract_dura_completion'
PARENT_RUN = '20261205-phase1-pamf-star-b-advisor-m144-r03'
PREVIOUS_RUN = '20261205-phase1-pamf-star-b-advisor-m144-r02'
ADAPTIVE_RUN = '20261205-phase1-pamf-adaptive-advisor-f3-r02'
ADVISOR = '20261124-phase1-pamf-advisor-data-m32-r01'
LINEAGE = '20261021-phase1-T1-DURA-G-lineage-m35-r01'
G_SEED = 2026092701
F_SEEDS = (2026092701, 2026092702, 2026092703)
TASKS = matrix.TASKS
VIEWS = matrix.VIEWS
READOUTS = ('raw', 'DURA-LU')


def settings():
    rows = [r for r in advisor_plan.matrix() if r['method'] == 'ssl']
    if len(rows) != 24 or len({r['setting'] for r in rows}) != 24:
        raise ValueError('Exactly the original 24 advisor data settings are required')
    return rows


def same_roles(a, b):
    fields = ('classes', 'source_rxs', 'source_days', 'counts')
    return (all(a.get(k) == b.get(k) for k in fields)
            and all(set(a['role_ids'][r]) == set(b['role_ids'][r])
                    and len(a['role_ids'][r]) == len(b['role_ids'][r]) for r in ('L_s', 'U_s', 'V')))


def selector(contract, old_ids, new_ids):
    roles = {r: set(map(str, contract['role_ids'][r])) for r in ('L_s', 'U_s', 'V')}
    if any(len(roles[r]) != contract['counts'][r] for r in roles) or any(
            roles[a] & roles[b] for a, b in (('L_s','U_s'), ('L_s','V'), ('U_s','V'))):
        raise ValueError('Source roles/counts overlap or differ')
    old = {str(x): i for i, x in enumerate(old_ids)}
    new = {str(x): i for i, x in enumerate(new_ids)}
    allowed = roles['L_s'] | roles['U_s']
    if not allowed.issubset(old.keys() | new.keys()):
        raise ValueError('Missing source IQ observation for contract-matched G')
    first = sorted((old[x], x) for x in allowed if x in old)
    second = sorted((new[x], x) for x in allowed if x not in old)
    ids = [x for _, x in first] + [x for _, x in second]
    return dict(ids=np.asarray(ids), kind=np.asarray([0]*len(first)+[1]*len(second), np.int64),
                position=np.asarray([i for i,_ in first]+[i for i,_ in second], np.int64),
                is_L=np.asarray([x in roles['L_s'] for x in ids], bool))


def prepare(runtime, root):
    project = Path(runtime['project'])
    ctx = base._read(runtime['context'])
    frozen = ctx['runtime']['frozen_sources']
    lineage = project / 'runs' / LINEAGE
    template = base._read(lineage / 'g_data' / 'selectors.json')['F0-LU']
    old_ids = np.load(Path(template['old_action']) / 'train' / 'physical_ids.npy', allow_pickle=False)
    new_cache = Path(template['new_cache'])
    new_ids = np.load(new_cache / 'physical_ids.npy', allow_pickle=False)
    if not (new_cache / 'complete.json').is_file():
        raise ValueError('Previously prepared source-only observation cache is incomplete')
    original = ctx['caches']['F0']['LU']
    f0_contract = base._read(original['G']['source_contract'])
    historical_train = base._read(lineage / 'm6-natural-G-LU-s2026092701' / 'source' / 'config.json')
    f0_tests = ctx['handles']['F0']['tests']
    parent = project / 'runs' / PARENT_RUN
    status = {}
    for row in settings():
        setting = row['setting']
        contract_path = project / 'runs' / ADVISOR / 'data' / setting / 'source_contract.json'
        contract = base._read(contract_path)
        if (contract['counts'] != row['counts'] or contract['source_rxs'] != row['source_rxs']
                or contract['source_days'] != row['source_days'] or contract['checkpoint_init'] != 'scratch_only'
                or contract['target_access_before_freeze'] or contract['U_TX_truth_read']):
            raise ValueError('Invalid fixed advisor source roles: ' + setting)
        prior = base._read(project / 'runs' / ADVISOR / 'configs' / f'score__{setting}-ssl-s{G_SEED}.json')
        target = root / 'G' / setting
        if same_roles(contract, f0_contract):
            if setting != 'leaveD0' or any(prior['tests'][t]['views_root'] != f0_tests[t]['views_root'] for t in TASKS):
                raise ValueError('Unexpected physical-role-equivalent historical G')
            g = original['G']
            legacy_cache = original['path']
            status[setting] = 'restore'
        else:
            arrays = selector(contract, old_ids, new_ids)
            select_path = root / 'selectors' / f'{setting}.npz'
            select_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(select_path, **arrays)
            source = target / 'source'
            cache = dict(template, selector=str(select_path), source_contract=str(contract_path), roles='LU',
                         reused_observations=int((arrays['kind'] == 0).sum()),
                         new_observations=int((arrays['kind'] == 1).sum()))
            train_config = dict(run_id=RUN, row_id=f'{setting}-G-LU', model_seed=G_SEED, stage='G',
                output_root=str(source), cache=cache, code_commit=runtime['code_commit'], frozen_sources=frozen,
                training_acceleration=historical_train['training_acceleration'])
            base.reject_truth(train_config)
            base._write(root / 'configs' / f'train_g__{setting}.json', train_config)
            g = dict(kind='contract_matched', roles='LU', source_contract=str(contract_path), checkpoint=str(source / 'r69' / 'final.pt'))
            legacy_cache = None
            status[setting] = 'train_g'
        restore = dict(run_id=RUN, setting=setting, source_contract=str(contract_path), source_cache=str(contract_path.parent),
                       g=g, frozen_sources=frozen, legacy_cache=legacy_cache,
                       tests={t:{'views_root':prior['tests'][t]['views_root']} for t in TASKS},
                       output_root=str(target / 'restored'))
        base.reject_truth(restore)
        base._write(root / 'configs' / f'restore__{setting}.json', restore)
        for seed in F_SEEDS:
            name = f'{setting}-ssl-s{seed}'
            predict = dict(run_id=RUN, row_id=name, setting=setting, model_seed=seed,
                source_contract=str(contract_path), frozen_sources=frozen,
                parent_config=str(parent / 'configs' / f'predict__{name}.json'),
                parent_root=str(parent), previous_root=str(project / 'runs' / PREVIOUS_RUN),
                original_root=str(project / 'runs' / ADVISOR), restored=str(target / 'restored'),
                tests=restore['tests'], classes=contract['classes'], source_days=contract['source_days'],
                views=list(VIEWS), readouts=list(READOUTS), output_root=str(root / 'readouts' / name / 'predictions'))
            base.reject_truth(predict)
            score_config = dict(run_id=RUN, row_id=name, model_seed=seed, protocol_id=setting,
                classes=contract['classes'], source_days=contract['source_days'], views=list(VIEWS),
                readouts=list(READOUTS), tests={t:prior['tests'][t] for t in TASKS},
                prediction_output=predict['output_root'], output_root=str(root / 'readouts' / name / 'scores'))
            base._write(root / 'configs' / f'predict__{name}.json', predict)
            base._write(root / 'configs' / f'score__{name}.json', score_config)
    smoke_config = base._read(project / 'runs' / '20261205-phase1-heldrx24-12-star-b-m3-r01' / 'smoke-config-2026092701.json')
    smoke_config['smoke_output'] = str(root / 'smoke.json')
    base._write(root / 'configs' / 'smoke.json', smoke_config)
    return status


def smoke(config):
    return matrix.smoke(config)


def train_g(config):
    base.reject_truth(config)
    if config['run_id'] != RUN or config['model_seed'] != G_SEED or config['stage'] != 'G' or config['cache']['roles'] != 'LU':
        raise ValueError('Only one registered source-only G per contract is allowed')
    from experiments.cric_dura_comparison.pipeline import worker
    return worker(config)


def restore(config):
    import torch
    from experiments.cric_dura_comparison.evaluation import handle
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_paper_completion.runner import activate
    from experiments.cric_dura_comparison.g_lineage import STAGES
    from experiments.pamf_stage2_inference.engine import InferenceEngine

    base.reject_truth(config)
    activate(config)
    from experiments.cric_dura_comparison.frozen_inference import load_G
    contract = base._read(config['source_contract'])
    spec = config['g']
    if spec['kind'] == 'original_F0_LU':
        g_contract = base._read(spec['source_contract'])
        if not same_roles(contract, g_contract):
            raise ValueError('Historical G source physical roles differ')
    else:
        g_contract = contract
        finished = base._read(Path(spec['checkpoint']).parent.parent / 'complete.json')
        if (finished['status'] != 'SOURCE_FROZEN' or finished['stages'] != list(STAGES)
                or finished['updates'] != 39520 or finished['checkpoint'] != spec['checkpoint']
                or any(finished[k] != 0 for k in ('TX_labels_read','F_reads','target_reads'))):
            raise ValueError('G must be frozen from the registered source-only lineage')
    model = load_G(spec, g_contract, 'cuda:0')
    engine = InferenceEngine(model, reuse=True, graph=True, native=False)
    source = np.load(Path(config['source_cache']) / 'L_s_x.npy', mmap_mode='r', allow_pickle=False)
    sample = tensor(np.asarray(source[:2], dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        if not torch.allclose(engine(sample)[0], model(sample), atol=1e-5, rtol=1e-5):
            raise ValueError('Frozen G graph/source output differs')
    out = Path(config['output_root'])
    out.mkdir(parents=True, exist_ok=False)
    previous = Path(config['legacy_cache']) if config.get('legacy_cache') else None
    if previous:
        old = base._read(previous / 'complete.json')
        if (old.get('status') != 'DURA_IQ_CACHE_COMPLETE' or old.get('truth_read') is not False
                or old.get('F_reads') != 0 or old.get('G') != spec):
            raise ValueError('Historical restored-IQ cache differs')
    paths = {}
    for task_index, task in enumerate(TASKS):
        manifest, ids, positions = handle(config['tests'][task]['views_root'], contract['classes'])
        clean = np.load(manifest['clean_ref'], mmap_mode='r', allow_pickle=False)
        folder = out / task
        folder.mkdir()
        np.save(folder / 'ids.npy', ids, allow_pickle=False)
        paths[task] = {}
        if previous:
            with np.load(previous / task / 'index.npz', allow_pickle=False) as old_index:
                if not np.array_equal(old_index['ids'], ids):
                    raise ValueError('Historical restored-IQ physical IDs differ')
        for view in VIEWS:
            if previous and view in base.VIEWS:
                old_path = previous / task / (view + '.npy')
                array = np.load(old_path, mmap_mode='r', allow_pickle=False)
                if array.shape != (len(ids), 2, 256) or array.dtype != np.float32:
                    raise ValueError('Historical restored-IQ shape differs')
                paths[task][view] = str(old_path)
                continue
            data = clean if view in matrix.WEAK or view == 'clean' else np.load(
                Path(manifest.get('observations_root', config['tests'][task]['views_root'])) / (view + '.npy'),
                mmap_mode='r', allow_pickle=False)
            generator = None
            if view in matrix.WEAK:
                generator = torch.Generator(device='cuda:0').manual_seed(matrix.CHANNEL_SEED + task_index * len(matrix.WEAK) + matrix.WEAK.index(view))
            output = folder / (view + '.npy')
            array = np.lib.format.open_memmap(output, mode='w+', dtype=np.float32, shape=(len(ids),2,256))
            with torch.inference_mode():
                for start in range(0, len(ids), 128):
                    selected = slice(start, start+128) if positions is None else positions[start:start+128]
                    x = tensor(np.ascontiguousarray(data[selected], dtype=np.float32), 'cuda:0')
                    if generator is not None:
                        x = matrix.weak_channel(x, view, generator)
                    y = engine(x)[0]
                    if y.shape != x.shape or not bool(torch.isfinite(y).all()):
                        raise FloatingPointError('Invalid frozen DURA IQ')
                    array[start:start+len(x)] = y.cpu().numpy()
            array.flush()
            paths[task][view] = str(output)
            print('CONTRACT_DURA_RESTORED', config['setting'], task, view, len(ids), flush=True)
    base._write(out / 'complete.json', dict(status='DURA_IQ_CACHE_COMPLETE', run_id=RUN, setting=config['setting'],
        G=spec, paths=paths, views=list(VIEWS), truth_read=False, F_reads=0, model_updates=0))


def ready_predict(config):
    name = config['row_id']
    parent, previous = Path(config['parent_root']), Path(config['previous_root'])
    current = Path(config['current_root']) if config.get('current_root') else None
    roots = ([current] if current is not None else []) + [parent, previous]
    pred = next((root / 'readouts' / name / 'predictions' for root in roots
                 if (root / 'readouts' / name / 'predictions' / 'complete.json').is_file()), None)
    if config['model_seed'] == matrix.ORIGINAL_SEED:
        source = Path(config['original_root']) / 'F' / name / 'source'
        source_run = ADVISOR
    else:
        source = next((root / 'F' / name / 'source' for root in roots
                       if (root / 'F' / name / 'source' / 'complete.json').is_file()), None)
        source_run = source.parents[2].name if source else None
    return pred, source, source_run


def predict(config):
    import torch
    from experiments.cric_dura_comparison.evaluation import handle
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_channel_pl.restored_source import snapshot, unchanged

    base.reject_truth(config)
    frozen = base._read(Path(config['restored']) / 'complete.json')
    if (frozen.get('status') != 'DURA_IQ_CACHE_COMPLETE' or frozen.get('run_id') != RUN
            or frozen.get('setting') != config['setting'] or frozen.get('truth_read') is not False
            or frozen.get('F_reads') != 0 or frozen.get('views') != list(VIEWS)):
        raise ValueError('Missing matched frozen DURA views')
    raw_path, source, source_run = ready_predict(config)
    if raw_path is None or source is None:
        raise ValueError('Matching classifier or raw prediction is not ready')
    raw_done = base._read(raw_path / 'complete.json')
    allowed_runs = config.get('allowed_raw_runs', (PARENT_RUN, PREVIOUS_RUN))
    if (raw_done.get('status') != 'ALL_PREDICTIONS_COMPLETE' or raw_done.get('row_id') != config['row_id']
            or raw_done.get('run_id') not in allowed_runs or raw_done.get('truth_read') is not False
            or raw_done.get('query_fit') is not False or raw_done.get('views') != list(VIEWS)
            or raw_done.get('readouts') != ['raw']):
        raise ValueError('Raw predictions belong to a different frozen row')
    f_config = base._read(config['parent_config'])
    f_config.update(source_output=str(source), source_identity=dict(run_id=source_run, row_id=config['row_id']))
    model, classify = matrix.reader(f_config)
    before = snapshot(model)
    out = Path(config['output_root'])
    out.mkdir(parents=True, exist_ok=False)
    counts = {}
    for task in TASKS:
        _, ids, _ = handle(config['tests'][task]['views_root'], config['classes'])
        cached_ids = np.load(Path(config['restored']) / task / 'ids.npy', allow_pickle=False)
        if not np.array_equal(ids, cached_ids):
            raise ValueError('Restored-IQ physical IDs differ')
        with np.load(raw_path / task / 'predictions.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['ids'], ids):
                raise ValueError('Frozen raw predictions use different physical IDs')
            values = {'raw__'+v: archive['raw__'+v].copy() for v in VIEWS}
        for view in VIEWS:
            iq = np.load(frozen['paths'][task][view], mmap_mode='r', allow_pickle=False)
            if iq.shape != (len(ids),2,256) or iq.dtype != np.float32:
                raise ValueError('Frozen DURA IQ shape differs')
            decisions = []
            with torch.inference_mode():
                for start in range(0, len(ids), 128):
                    x = tensor(np.ascontiguousarray(iq[start:start+128]), 'cuda:0')
                    logits = classify(x, view)
                    if logits.shape != (len(x),len(config['classes'])) or not bool(torch.isfinite(logits).all()):
                        raise FloatingPointError('Invalid frozen PAMF+DURA logits')
                    decisions.extend(logits.argmax(1).cpu().tolist())
            values['DURA-LU__'+view] = np.asarray(decisions, np.int64)
            print('CONTRACT_DURA_PREDICTED',config['row_id'],task,view,len(ids),flush=True)
        folder = out / task
        folder.mkdir()
        np.savez(folder / 'predictions.npz', ids=ids, **values)
        counts[task] = dict(count=len(ids), views=list(VIEWS), readouts=list(READOUTS))
    if not unchanged(model, before):
        raise ValueError('Frozen classifier changed')
    base._write(out / 'complete.json', dict(status='ALL_PREDICTIONS_COMPLETE',run_id=RUN,row_id=config['row_id'],
        tests=counts,views=list(VIEWS),readouts=list(READOUTS),truth_read=False,query_fit=False))


def score(config):
    return matrix.score(config)


def parent_status(path):
    path=Path(path)
    return base._read(path)['status'] if path.is_file() else None


def select_scored(records, item, task, route, dates):
    selected = [r for r in records if r['test']==task and r['readout']==route
                and (r['dimension']=='overall' if item['endpoint'] is None else
                     r['dimension']=='date' and r['stratum']==dates[item['endpoint']])]
    if not selected and item['endpoint'] is not None:
        return []
    if {r['view'] for r in selected} != set(VIEWS):
        raise ValueError('Incomplete scene or date scoring')
    return selected


def analyze(runtime, root):
    from experiments.cric_dura_comparison.evaluation import DATES
    per_seed = []
    for item in settings():
        setting = item['setting']
        for seed in F_SEEDS:
            name = f'{setting}-ssl-s{seed}'
            result = base._read(root / 'readouts' / name / 'scores' / 'scores.json')
            if result.get('truth_last') is not True or result.get('model_seed') != seed:
                raise ValueError('Missing paired truth-last score')
            included = Counter()
            for task in TASKS:
                for route in READOUTS:
                    selected = select_scored(result['results'], item, task, route, DATES)
                    if not selected:
                        continue
                    included[route] += 1
                    for r in selected:
                        per_seed.append(dict(setting=setting,model_seed=seed,task=task,readout=route,
                                             view=r['view'],count=r['count'],accuracy=r['accuracy'],macro_f1=r['macro_f1']))
                    six=[r for r in selected if r['view'] in base.VIEWS[1:]]
                    per_seed.append(dict(setting=setting,model_seed=seed,task=task,readout=route,
                        view='six_practical_mean',count=six[0]['count'],accuracy=statistics.mean(r['accuracy'] for r in six),
                        macro_f1=statistics.mean(r['macro_f1'] for r in six)))
            if any(included[route] == 0 for route in READOUTS):
                raise ValueError('No registered population contains the requested endpoint')
    groups = {}
    for r in per_seed:
        groups.setdefault((r['setting'],r['task'],r['readout'],r['view']),[]).append(r)
    summary=[]
    for key, values in groups.items():
        if {v['model_seed'] for v in values} != set(F_SEEDS) or len({v['count'] for v in values}) != 1:
            raise ValueError('Three matched F seeds required')
        row=dict(zip(('setting','task','readout','view'),key),seed_n=3,count=values[0]['count'])
        for metric in ('accuracy','macro_f1'):
            row[metric+'_mean']=statistics.mean(v[metric] for v in values)
            row[metric+'_sd']=statistics.stdev(v[metric] for v in values)
        summary.append(row)
    out=root/'analysis'
    out.mkdir(exist_ok=False)
    for name, data in (('per_seed.csv',per_seed),('summary.csv',summary)):
        with (out/name).open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    base._write(out/'complete.json',dict(status='ANALYZED',settings=len(settings()),F_seeds=3,
        one_contract_matched_G_per_setting=True,truth_last=True,target_feedback_forbidden=True))


def dispatch(runtime):
    root = Path(runtime['run_root'])
    root.mkdir(parents=True, exist_ok=False)
    (root/'logs').mkdir()
    state = dict(status='PREPARING',pid=os.getpid(),code_commit=runtime['code_commit'],jobs={})
    state_path=root/'pipeline_state.json'
    base._write(state_path,state)
    g_stages=prepare(runtime,root)
    f_stages={f"{r['setting']}-ssl-s{seed}":'WAITING' for r in settings() for seed in F_SEEDS}
    active, failed = {}, {}

    def launch(action, name, gpu):
        key=action if name is None else f'{action}__{name}'
        config=root/'configs'/('smoke.json' if name is None else key+'.json')
        command=[runtime['python'],'-u','-m',MODULE,action,'--config',str(config)]
        env=dict(os.environ,PYTHONPATH=runtime['release_root'],CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        log=root/'logs'/(key+'.log')
        with log.open('x') as stream:
            child=subprocess.Popen(command,cwd=runtime['release_root'],env=env,stdin=subprocess.DEVNULL,
                                   stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        info=dict(status='RUNNING',pid=child.pid,gpu=gpu,cwd=runtime['release_root'],argv=command,log=str(log))
        state['jobs'][key]=info
        base._write(state_path,state)
        return child,info

    def other_busy():
        busy=set()
        for owner in (PARENT_RUN,ADAPTIVE_RUN):
            path=Path(runtime['project'])/'runs'/owner/'pipeline_state.json'
            if not path.is_file():
                continue
            other=base._read(path)
            busy.update(j.get('gpu') for j in other.get('jobs',{}).values()
                        if j.get('status')=='RUNNING' and (Path('/proc')/str(j.get('pid'))).exists())
        return busy

    try:
        state['status']='WAITING_FOR_SMOKE_GPU'
        base._write(state_path,state)
        while True:
            available=[g for g in resources.available(dict(runtime,min_free_mib=PREDICT_FREE_MIB)) if g not in other_busy()]
            if available:
                break
            time.sleep(15)
        child,info=launch('smoke',None,available[0]);rc=child.wait()
        info.update(status='COMPLETE' if not rc else 'FAILED',exit_code=rc)
        if rc or base._read(root/'smoke.json')['status']!='PASS':
            raise RuntimeError('Real-checkpoint source smoke failed')
        while True:
            for key,(child,info,action,name) in list(active.items()):
                rc=child.poll()
                if rc is None:
                    continue
                del active[key]
                artifact=(root/'G'/name/'source'/'complete.json' if action=='train_g' else
                          root/'G'/name/'restored'/'complete.json' if action=='restore' else
                          root/'readouts'/name/('predictions' if action=='predict' else 'scores')/'complete.json')
                expected={'train_g':'SOURCE_FROZEN','restore':'DURA_IQ_CACHE_COMPLETE',
                          'predict':'ALL_PREDICTIONS_COMPLETE','score':'SCORED_COMPLETE'}[action]
                ok=rc==0 and artifact.is_file() and base._read(artifact).get('status')==expected
                info.update(status='COMPLETE' if ok else 'FAILED',exit_code=rc)
                if not ok:
                    failed[key]=info
                elif action=='train_g':
                    g_stages[name]='restore'
                elif action=='restore':
                    g_stages[name]='RESTORED'
                elif action=='predict':
                    f_stages[name]='score'
                else:
                    f_stages[name]='SCORED'
            if not failed:
                busy={info['gpu'] for _,info,_,_ in active.values()} | other_busy()
                scorer=next((name for name,stage in f_stages.items() if stage=='score' and ('score__'+name) not in active),None)
                if scorer is not None and None not in busy:
                    active['score__'+scorer]=(*launch('score',scorer,None),'score',scorer)
                pred_gpus=resources.available(dict(runtime,min_free_mib=PREDICT_FREE_MIB))
                train_gpus=set(resources.available(dict(runtime,min_free_mib=TRAIN_FREE_MIB)))
                for gpu in pred_gpus:
                    if gpu in busy:
                        continue
                    restore_name=next((name for name,s in g_stages.items() if s=='restore' and ('restore__'+name) not in active),None)
                    ready=[]
                    for name,stage in f_stages.items():
                        if stage!='WAITING' or ('predict__'+name) in active:
                            continue
                        config=base._read(root/'configs'/f'predict__{name}.json')
                        if g_stages[config['setting']]!='RESTORED':
                            continue
                        pred,source,_=ready_predict(config)
                        if pred is not None and source is not None and (source/'complete.json').is_file():
                            ready.append(name)
                    train_name=next((name for name,s in g_stages.items() if s=='train_g' and ('train_g__'+name) not in active),None)
                    choice=('restore',restore_name) if restore_name else ('predict',ready[0]) if ready else (
                           ('train_g',train_name) if train_name and gpu in train_gpus else (None,None))
                    action,name=choice
                    if name is not None:
                        key=f'{action}__{name}'
                        active[key]=(*launch(action,name,gpu),action,name)
                        busy.add(gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else ('RUNNING' if active else 'WAITING_DEPENDENCIES_OR_GPU'),
                         G_stages=dict(Counter(g_stages.values())),F_stages=dict(Counter(f_stages.values())),
                         failed=failed,updated_at=time.time())
            base._write(state_path,state)
            if failed and not active:
                return
            if all(s=='RESTORED' for s in g_stages.values()) and all(s=='SCORED' for s in f_stages.values()):
                break
            parent=parent_status(Path(runtime['project'])/'runs'/PARENT_RUN/'pipeline_state.json')
            if parent in ('FAILED','PARTIAL_TECHNICAL_FAILURE') and not active:
                state['status']='BLOCKED_PARENT'
                base._write(state_path,state)
                return
            time.sleep(15)
        state['status']='ANALYZING'
        base._write(state_path,state)
        analyze(runtime,root)
        state['status']='ANALYZED'
        base._write(state_path,state)
    except Exception as exc:
        state.update(status='FAILED',error=str(exc))
        base._write(state_path,state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('dispatch','smoke','train_g','restore','predict','score'))
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    globals()[args.action](base._read(args.config))
