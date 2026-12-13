"""N607 launcher. Single dispatch owner, standalone train, predict, score processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter

from .design import (OUT, RELEASE, SEEDS, PARAMS, STAGES, PYTHON, MODULE, RUN,
                     build, original, prepare, row_id)
from experiments.cric_dura_comparison.io import read, write

sys.path.insert(0, str(RELEASE / 'code'))
END = {'train': 'SOURCE_FROZEN', 'predict': 'PREDICTIONS_COMPLETE', 'score': 'SCORED_COMPLETE'}
MIN_FREE = 6144
MAX_PER_CARD = 2


def smoke():
    from experiments.pamf_paper_completion.runner import activate
    from experiments.pamf_paper_completion.plan import validate_config
    c = original('train', SEEDS[0])
    validate_config(c)
    activate(c)
    import torch
    from experiments.pamf_paper_completion.model import ce_build
    from experiments.standard_ce_baselines.predict import check
    src = Path(c['output_root'])
    payload = torch.load(src / 'last.pt', map_location='cpu', weights_only=False)
    config = dict(c, source_output=str(src))
    import experiments.standard_ce_baselines.source as trainer
    import experiments.standard_ce_baselines.predict as predictor
    trainer.SUPPORTED = predictor.SUPPORTED = (*trainer.SUPPORTED, c['variant'])
    check(config, read(src/'completion.json'), read(src/'initialization.json'),
          read(src/'source_contract.json'), read(c['source_contract']),
          read(src/'resolved_config.json'), payload, read(src/'freeze.json'))
    ref = ce_build(c['variant'], SEEDS[0])
    ref.load_state_dict(payload['model'], strict=True)
    with torch.no_grad():
        for net in [ref] + [build(k, SEEDS[0]) for k in PARAMS]:
            y = net.cuda().eval()(torch.zeros(2, 2, 256, device='cuda'))
            if y.shape != (2, 6) or not torch.isfinite(y).all():
                raise ValueError('Invalid no-query logits')
    write(OUT/'smoke.json', dict(status='PASS', query_read=False, reference=str(src/'last.pt'),
                                parameters=PARAMS, inherited_by_training=False))


def worker(stage, row):
    if stage == 'smoke':
        return smoke()
    c = read(OUT/'configs'/f'{stage}__{row}.json')
    if (c['run_id'] != RUN or c['model_seed'] not in SEEDS or c['variant'] not in PARAMS
            or row_id(c['variant'], c['model_seed']) != row or c['row_id'] != row):
        raise ValueError('Unregistered row')
    if stage == 'score':
        from experiments.pamf_paper_completion.evaluation import score
        return score(c)
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.pamf_paper_completion import model, plan
    # One stage per interpreter. Keep the original CE trainer and frozen predictor.
    plan.CE_VARIANT = c['variant']
    model.ce_build = build
    if stage == 'train':
        from experiments.pamf_paper_completion.source import train_ce
        return train_ce(c)
    if stage == 'predict':
        from experiments.pamf_paper_completion.evaluation import predict
        return predict(c)
    raise ValueError(stage)


def cards():
    cmd = ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits']
    return dict(tuple(map(int, line.split(','))) for line in
                subprocess.check_output(cmd, text=True).splitlines())


def launch(stage, row, gpu, free):
    path = OUT/'logs'/f'{stage}__{row}.log'
    argv = [PYTHON, '-u', '-m', MODULE, stage, row]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu))
    with path.open('x') as log:
        p = subprocess.Popen(argv, cwd=RELEASE, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    info = dict(pid=p.pid, gpu=gpu, free_MiB=free, stage=stage, row=row, argv=argv,
                log=str(path), started=time.time(), status='RUNNING')
    print(json.dumps(info), flush=True)
    return p, info


def dispatch():
    OUT.mkdir(exist_ok=False)
    (OUT/'logs').mkdir()
    state = dict(status='PREPARING', pid=os.getpid(), cwd=os.getcwd(), started=time.time(),
                 commit=(RELEASE/'release_commit.txt').read_text().strip(), jobs={})

    def save():
        state.update(updated=time.time(), counts=dict(Counter(j['status'] for j in state['jobs'].values())))
        tmp = OUT/'state.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(OUT/'state.json')

    save()
    prepare(state['commit'])
    state['status'] = 'SMOKE_WAITING'
    save()
    while True:
        free = cards()
        gpu = max(free, key=free.get)
        if free[gpu] >= MIN_FREE:
            break
        time.sleep(15)
    proc, state['smoke'] = launch('smoke', 'reference', gpu, free[gpu])
    state['status'] = 'SMOKE_RUNNING'
    save()
    if proc.wait() or read(OUT/'smoke.json')['status'] != 'PASS':
        state['status'] = 'FAILED_SMOKE'
        save()
        return 1
    state['smoke']['status'] = 'PASS'
    state['status'] = 'RUNNING'
    rows = [row_id(v, s) for s in SEEDS for v in PARAMS]
    todo = {row: 'train' for row in rows}
    active = {}
    failed = []
    while active or (todo and not failed):
        for row, (proc, info) in list(active.items()):
            if proc.poll() is None:
                continue
            stage = info['stage']
            cfg = read(OUT/'configs'/f'{stage}__{row}.json')
            path = Path(cfg['output_root'])/'complete.json'
            ok = proc.returncode == 0 and path.exists() and read(path)['status'] == END[stage]
            info.update(status='COMPLETE' if ok else 'FAILED', ended=time.time(), rc=proc.returncode)
            del active[row]
            if not ok:
                failed.append(row)
            elif stage != 'score':
                todo[row] = STAGES[STAGES.index(stage)+1]
        used = Counter(item['gpu'] for _, item in active.values())
        free = cards() if todo and not failed else {}
        for row, stage in sorted(todo.items(), key=lambda item: -STAGES.index(item[1])):
            if failed:
                break
            if stage == 'score':
                if used[None]:
                    continue
                gpu = None
            else:
                choices = [g for g in free if g in range(8) and free[g] >= MIN_FREE and used[g] < MAX_PER_CARD]
                if not choices:
                    break
                gpu = min(choices, key=lambda g: (used[g], -free[g]))
            proc, info = launch(stage, row, gpu, free.pop(gpu, None))
            active[row] = (proc, info)
            state['jobs'][stage+'__'+row] = info
            used[gpu] += 1
            del todo[row]
        state.update(queued=todo, failed=failed, status='DRAIN_TECHNICAL_FAILURE' if failed else 'RUNNING')
        save()
        if active or (todo and not failed):
            time.sleep(12)
    state['status'] = 'PARTIAL_TECHNICAL_FAILURE' if failed else 'SCORED_COMPLETE'
    save()
    return int(bool(failed))


if __name__ == '__main__':
    if sys.argv[1] == 'dispatch':
        sys.exit(dispatch())
    worker(*sys.argv[1:])
