"""Source training, frozen predictions and independent truth-last scoring."""
import argparse
from collections import Counter
from pathlib import Path
import os
import subprocess
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_comparison_matrix.plan import ADVISOR, CONTEXT, SHEN
from experiments.practical_full_2x2.cache import atomic
from experiments.practical_full_2x2.plan import TASKS, VIEWS
from .plan import COMMAND, GPUS, MAX_GPU_WORKERS, MODULE, PROJECT, PYTHON, RELEASE, ROOT, RUN, row_name, settings


def prepare(commit, root):
    ctx = read(CONTEXT)
    jobs = []

    def add(stage, name, config, deps=()):
        key = f'{stage}__{name}'
        path = root / 'configs' / (key + '.json')
        write(path, config)
        jobs.append(dict(key=key, name=name, stage=stage, config=str(path), dependencies=list(deps)))
        return key

    for setting, spec in settings().items():
        paper = spec['kind'] == 'paper'
        if paper:
            h = ctx['handles'][setting]
            folder, tests = h['source_cache'], h['tests']
        else:
            folder = str(PROJECT / 'runs' / ADVISOR / 'data' / setting)
            cfg = PROJECT / 'runs' / ADVISOR / 'configs' / f"score__{setting}-ssl-s{spec['model_seed']}.json"
            tests = read(cfg)['tests']
        contract_path = str(Path(folder) / 'source_contract.json')
        contract = read(contract_path)
        if not paper and any(contract[k] != spec[k] for k in ('source_rxs', 'source_days', 'counts')):
            raise ValueError(f'Supplement source contract differs: {setting}')
        tasks = TASKS if paper else ('cross_rx', 'cross_both')
        for seed in spec['seeds']:
            name = row_name(setting, seed)
            source = root / 'F' / name / 'source'
            base = root / 'readouts' / name
            common = dict(run_id=RUN, row_id=name, model_seed=seed)
            train = dict(common, code_commit=commit, source_cache=folder, source_contract=contract_path,
                         output_root=str(source), recipe='paper_pdp_half', pl_threshold=0.95,
                         pl_start_epoch=26, pl_weight=1.0)
            dep = add('train', name, train)
            shared = dict(common, protocol_id=setting, classes=contract['classes'],
                          source_days=contract['source_days'], readouts=['raw', 'DURA-LU'] if paper else ['raw'],
                          views=list(VIEWS))
            pred = dict(shared, source_output=str(source), source_contract=contract_path,
                        output_root=str(base / 'predictions'), frozen_source=dict(run_id=RUN, row_id=name),
                        reuse_raw=None, tests={t: {'views_root': tests[t]['views_root']} for t in tasks})
            if paper:
                pred.update(G_roles='LU', restored_cache=ctx['caches'][setting]['LU']['path'])
            dep = add('predict', name, pred, (dep,))
            score = dict(shared, output_root=str(base / 'scores'), prediction_output=str(base / 'predictions'),
                         tests={t: tests[t] for t in tasks})
            add('score', name, score, (dep,))
    write(root / 'jobs.json', jobs)
    if len(jobs) != 315:
        raise ValueError('Expected 105 matched training, prediction and scoring rows')
    return jobs


def worker(stage, config):
    from experiments.practical_full_2x2.compat import numerical_policy
    numerical_policy()
    if stage == 'train':
        from experiments.shen_wisig.runner import train
        return train(config, 'cuda:0')
    if stage == 'smoke':
        import torch
        from experiments.cric_dura_comparison.f_data import SourceDataset
        from experiments.pamf_comparison_matrix.runner import shen_reader
        from experiments.shen_wisig.runner import create_model, pseudo_loss, smoke, source_contract
        Path(config['output_root']).parent.mkdir(parents=True, exist_ok=False)
        smoke(config, 'cuda:0')
        u = SourceDataset(config['source_cache'], 'U_s', source_contract(config))
        if 'y' in u.metadata or len(u) < 2:
            raise ValueError('U must have hidden transmitter labels')
        model = create_model('cuda:0', config['recipe'], len(source_contract(config)['source_rxs']),
                             len(source_contract(config)['classes']))
        actual_logits = model.classify_features(model.features(u.x[:2].to('cuda:0')))
        actual_loss, _ = pseudo_loss(actual_logits, config['pl_threshold'])
        actual_loss.backward()
        if not torch.isfinite(actual_loss) or not torch.isfinite(actual_logits).all():
            raise ValueError('Real U_s forward and pseudo-label loss failed')
        seed = config['model_seed']
        old_source = PROJECT / 'runs' / SHEN / f's{seed}' / 'source'
        reference = shen_reader(old_source, source_contract(config), seed,
                                dict(run_id=SHEN, row_id=f'shen-wisig-main-s{seed}'), 'cuda:0')
        with torch.inference_mode():
            reference_logits = reference.classify_features(reference.features(u.x[:2].to('cuda:0')))
        if not torch.isfinite(reference_logits).all():
            raise ValueError('Existing exact-contract checkpoint reader failed')
        logits = torch.tensor([[10., 0.], [0., 0.]], device='cuda:0', requires_grad=True)
        loss, accepted = pseudo_loss(logits, 0.95)
        loss.backward()
        if accepted != 1 or not torch.isfinite(logits.grad).all():
            raise ValueError('PL threshold or gradient smoke failed')
        return
    from experiments.practical_full_2x2 import evaluation
    tasks = tuple(config['tests'])
    if stage == 'score':
        return evaluation.score(config, task_names=tasks)
    evaluation.reject_truth(config)
    from experiments.pamf_comparison_matrix.runner import shen_reader
    model = shen_reader(config['source_output'], read(config['source_contract']), config['model_seed'],
                        config['frozen_source'], 'cuda:0')
    classify = lambda x, _: model.classify_features(model.features(x))
    return evaluation.predict(config, classify_view=classify, task_names=tasks, reuse_raw=None)


def spawn(root, job, gpu):
    log = root / 'logs' / (job['key'] + '.log')
    cmd = [PYTHON, '-u', '-m', MODULE, job['stage'], '--config', job['config']]
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
               PYTHONPATH=f"{RELEASE}:{RELEASE / 'code'}", OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2')
    with log.open('x') as output:
        process = subprocess.Popen(cmd, cwd=RELEASE, env=env, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)
    info = dict(stage=job['stage'], pid=process.pid, gpu=gpu, argv=cmd, cwd=str(RELEASE), log=str(log))
    print('LAUNCH', job['key'], info, flush=True)
    return process, info


def resources():
    """Record available memory and existing compute processes for each GPU."""
    gpu_lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                         '--format=csv,noheader,nounits'], text=True).splitlines()
    gpu_info = {}
    by_uuid = {}
    for line in gpu_lines:
        index, uuid, free = (v.strip() for v in line.split(','))
        gpu_info[int(index)] = {'free': int(free), 'compute_processes': 0}
        by_uuid[uuid] = int(index)
    lines = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                     '--format=csv,noheader'], text=True).splitlines()
    for line in lines:
        if not line.strip():
            continue
        uuid, _pid = (v.strip() for v in line.split(','))
        if uuid not in by_uuid:
            raise ValueError('GPU compute process has an unknown physical GPU')
        gpu_info[by_uuid[uuid]]['compute_processes'] += 1
    return gpu_info


def available(gpu_info, busy):
    return next((g for g in GPUS if g not in busy and g in gpu_info and
                 gpu_info[g]['free'] >= 11000), None)


def dispatch(runtime):
    root = Path(ROOT)
    root.mkdir(exist_ok=False)
    (root / 'logs').mkdir()
    status = root / 'pipeline_state.json'
    state = dict(status='PREPARING', controller_pid=os.getpid(), code_commit=runtime['code_commit'])
    atomic(status, state)
    try:
        jobs = prepare(runtime['code_commit'], root)
        free = resources()
        gpu = available(free, set())
        while gpu is None:
            atomic(status, dict(state, status='WAITING_SMOKE_GPU', gpu_free=free))
            time.sleep(30)
            free = resources()
            gpu = available(free, set())
        smoke_config = read(jobs[0]['config'])
        smoke_config['output_root'] = str(root / 'smoke' / 'source')
        smoke_path = root / 'configs' / 'smoke.json'
        write(smoke_path, smoke_config)
        p, info = spawn(root, dict(key='smoke', stage='smoke', config=str(smoke_path)), gpu)
        info['admission'] = free[gpu]
        atomic(status, dict(state, status='SMOKE_RUNNING', active={'smoke': info}))
        if p.wait() or read(root / 'smoke' / 'smoke.json')['status'] != 'PASS':
            raise ValueError('Source-only smoke failed')
        active, done, failures = {}, {}, Counter()
        while len(done) < len(jobs):
            for key, (p, info) in list(active.items()):
                code = p.poll()
                if code is not None:
                    done[key] = dict(info, status='FAILED' if code else 'COMPLETE', exit_code=code)
                    if code:
                        failures[info['stage']] += 1
                    del active[key]
            free = resources()
            busy = {i['gpu'] for _, i in active.values() if i['gpu'] is not None}
            cpu_busy = any(i['gpu'] is None for _, i in active.values())
            for job in sorted(jobs, key=lambda j: {'score': 0, 'predict': 1, 'train': 2}[j['stage']]):
                key, stage, deps = job['key'], job['stage'], job['dependencies']
                if key in active or key in done:
                    continue
                if any(dep in done and done[dep]['status'] != 'COMPLETE' for dep in deps) or failures[stage] >= 2:
                    done[key] = dict(status='BLOCKED', stage=stage)
                    continue
                if not all(dep in done for dep in deps):
                    continue
                if stage == 'score':
                    if cpu_busy:
                        continue
                    gpu, cpu_busy = None, True
                else:
                    if len(busy) >= MAX_GPU_WORKERS:
                        continue
                    gpu = available(free, busy)
                    if gpu is None:
                        continue
                    busy.add(gpu)
                active[key] = spawn(root, job, gpu)
                if gpu is not None:
                    active[key][1]['admission'] = free[gpu]
            atomic(status, dict(state, status='RUNNING', active={k: v for k, (_, v) in active.items()},
                                finished=done, counts=dict(Counter(v['status'] for v in done.values())),
                                total_jobs=len(jobs)))
            if len(done) < len(jobs):
                time.sleep(15)
        atomic(status, dict(state, status='JOBS_FINISHED', finished=done,
                            counts=dict(Counter(v['status'] for v in done.values()))))
    except Exception as exc:
        atomic(status, dict(state, status='FAILED', error=str(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'train', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    dispatch(read(args.config)) if args.action == 'dispatch' else worker(args.action, read(args.config))
