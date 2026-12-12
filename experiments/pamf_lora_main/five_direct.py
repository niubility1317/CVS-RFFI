"""LoRa direct identification: five fixed baselines, two new seeds plus a frozen seed."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .data import TARGET, VIEWS

RUN = '20261213-phase1-lora-five-direct-m15-r01'
OLD = 2026092702
SEEDS = (2026092701, OLD, 2026092703)
METHODS = ('riei', 'sdg', 'drift', 'ibrff', 'author')
LIMIT = 2000
MIN_FREE = dict(riei=6200, drift=4700, ibrff=3300, sdg=5000, author=3100)
MODULE = 'experiments.pamf_lora_main.five_direct'


def read(file):
    return json.loads(Path(file).read_text(encoding='utf8'))


def write(file, value, *, state=False):
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    dest = file.with_suffix('.tmp') if state else file
    with dest.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
    if state:
        dest.replace(file)


def validate_job(c, kind):
    if c['method'] not in METHODS or c['seed'] not in SEEDS or c['run_id'] != RUN:
        raise ValueError('Unknown LoRa row')
    if kind != 'predict' and any('target' in k.lower() or 'query' in k.lower() for k in c):
        raise ValueError('No target handles in source job')
    if kind == 'train' and c['seed'] == OLD:
        raise ValueError('Prior seed is frozen')
    if kind == 'smoke' and c['seed'] != OLD:
        raise ValueError('Smoke uses only the frozen reference')


def configure(c):
    from . import native_iq_train as train, native_iq_drift_raw as runner
    from . import ra_author_pl as base
    from . import native_iq_full8192_riei, native_iq_full8192_drift_pl095, native_iq_full8192_ibrff
    from . import native_iq_sdg_b32, ra_author_w24sat_pl095
    method = c['method']
    base._numerics()
    if method == 'author':
        ra_author_w24sat_pl095.configure()
        return
    if method == 'sdg':
        train.BUDGETS[method] = native_iq_sdg_b32.BUDGET
    else:
        {'riei': native_iq_full8192_riei, 'drift': native_iq_full8192_drift_pl095,
         'ibrff': native_iq_full8192_ibrff}[method].configure()
        if runner.METHOD != method:
            raise ValueError('Method binding mismatch')
        train.BUDGETS[method] = runner.BUDGET
        train.common._step = runner.paper_step
    train.configure_common()
    if train.THRESHOLD != .95 or train.BUDGETS[method][:2] != (200, 32):
        raise ValueError('PL or training schedule differs')


def row_name(method, seed):
    return f"{'pl' if method == 'author' else method}-{seed}"


def cache_labeled(train):
    # Only L_s and its two raw augmented draws have 2800 packets. Keep the
    # original arrays alive and index by their distinct backing addresses.
    original = train.sample_iq
    cached = {}

    def sample(data, ids, method, device):
        if data.shape != (2800, 8192):
            return original(data, ids, method, device)
        key = data.ctypes.data
        if key not in cached:
            import torch
            pieces = [original(data, slice(i, i+32), method, device) for i in range(0, len(data), 32)]
            cached[key] = data, torch.cat(pieces)
        return cached[key][1].index_select(0, torch_indices(ids, device))
    train.sample_iq = sample


def torch_indices(ids, device):
    import torch
    return torch.tensor(ids.tolist(), dtype=torch.long, device=device)


def fit(c):
    import torch
    from . import native_iq_train as train, ra_author_pl as base
    from . import ra_author_w24sat as author
    method = c['method']
    torch.cuda.set_per_process_memory_fraction(c['gpu_memory_fraction'], 0)
    if method == 'author':
        a = {key: c[key] for key in ('run_id', 'run_root', 'source_root', 'code_commit', 'seed')}
        author.train(dict(a, variant='pl'))
        return
    if method == 'riei' and not c['riei_activation_checkpoint']:
        from . import native_iq_full8192_adapter as full
        train.models.build = full._original_build
    cache_labeled(train)
    train.train(c)


def load_frozen(c, device):
    from . import native_iq_train as train, ra_author_pl as base
    method, seed = c['method'], c['seed']
    parent = Path(c['parent_root'] if seed == OLD else c['run_root'])
    folder = parent / 'F' / row_name(method, seed)
    record = read(folder / 'complete.json')
    rc = read(folder / 'resolved_config.json')
    name = 'best.pt' if method == 'author' else ('stage2.pt' if method == 'ibrff' else 'stage1.pt')
    if (rc['source_root'] != c['source_root'] or rc['seed'] != seed or rc['run_id'] != parent.name
            or rc['code_commit'] != (c['parent_commit'] if seed == OLD else c['code_commit'])
            or record['status'] != 'SOURCE_FROZEN' or record['seed'] != seed
            or record['target_reads'] or record['U_truth_reads']
            or (seed == OLD and record['epoch'] != c['parent_epoch'])):
        raise ValueError('Incompatible source, code or checkpoint provenance')
    if method == 'author':
        if rc['plain_pl_threshold'] != .95 or record['training_satellite_batches'] != 112*88:
            raise ValueError('Author PL or augmentation differs')
        model = base.AuthorRA()
    else:
        if (rc['input_shape'] != [2, 8192] or rc['pl_threshold'] != .95 or rc['method'] != method
                or record['checkpoint'] != name or rc['satellite_root'] != c['satellite_root']):
            raise ValueError('Native packet contract differs')
        model = train.models.build(method, c)
    state = base._load(folder / name, 'cpu')
    key, expected = ('variant', 'pl') if method == 'author' else ('method', method)
    if (record[key] != expected or state[key] != expected or state['seed'] != seed
            or state['epoch'] != record['epoch'] or state['target_reads'] or state['U_truth_reads']):
        raise ValueError('Selected checkpoint differs from source result')
    model.load_state_dict(state['state_dict'], strict=True)
    return model.to(device).eval(), record, rc, parent


def forward(model, method, packets, device):
    from . import native_iq_train as train, ra_author_pl as base
    if method == 'author':
        iq = base._tensor_packets(packets, slice(None), device)
        return model(base.author_spectrogram(iq), return_rx=False)
    return train.models.identity(model, method, train.iq_tensor(packets, method, device))


def smoke(c):
    import torch
    from . import native_iq_train as train, ra_author_w24sat as aug
    from .full_packet_views import native, source_contract
    sys.path.insert(0, str(Path.cwd() / 'code'))
    source = Path(c['source_root'])
    clean = native(source, 'L_s', source_contract(source)['counts']['L_s'])[:4]
    model, _, _, _ = load_frozen(c, 'cpu')
    sat = np.stack([aug.native_w24_satellite(x, VIEWS[1], 'b200_1', i, 'source-smoke')
                    for i, x in enumerate(clean)])
    with torch.no_grad():
        for iq in (clean, sat):
            q = forward(model, c['method'], iq, 'cpu')
            if q.shape != (4, 10) or not torch.isfinite(q).all():
                raise ValueError('Invalid real-checkpoint no-query logits')
    print('SOURCE_SMOKE_PASS', c['method'], 'target_reads=0', flush=True)


def generate(task):
    from .full_packet_views import native
    from .ra_author_w24sat import native_w24_satellite
    src, dest, rx, view = task
    raw = native(Path(src), rx, LIMIT)
    out = np.lib.format.open_memmap(dest, mode='w+', dtype=np.complex64, shape=raw.shape)
    for i, packet in enumerate(raw):
        out[i] = native_w24_satellite(packet, view, rx, i, 'target')
    out.flush()
    return rx, view


def cache(c):
    from .full_packet_views import target_contract
    sys.path.insert(0, str(Path.cwd() / 'code'))
    target_contract(Path(c['target_root']))
    folder = Path(c['run_root']) / 'full_iq'
    folder.mkdir()
    jobs = [(c['target_root'], folder / f'{rx}-{v}.npy', rx, v) for rx in TARGET for v in VIEWS[1:]]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for rx, v in pool.map(generate, jobs):
            print('FULL_NATIVE', rx, v, flush=True)
    write(folder / 'complete.json', dict(receivers=TARGET, views=VIEWS[1:], per_rx=LIMIT, truth_read=False))


def predict(c):
    import torch
    from . import ra_author_pl as base
    from .full_packet_views import native, target_contract
    root, source = Path(c['run_root']), Path(c['target_root'])
    method, seed = c['method'], c['seed']
    variant = 'pl' if method == 'author' else method
    row = row_name(method, seed)
    model, record, rc, parent = load_frozen(c, 'cuda:0')
    if method == 'author':
        labeled = base._source(c['source_root'])['L_s']
        record['train'] = base._validate(model, labeled, np.arange(len(labeled[0])), 'cuda:0')
    target_contract(source)
    out = root / 'predictions' / row
    out.mkdir(exist_ok=False, parents=True)
    old = parent / 'predictions' / row
    if seed == OLD and read(old / 'complete.json') != dict(status='PREDICTIONS_FROZEN',
            seed=seed, variant=variant, views=['clean'], receivers=list(TARGET),
            per_receiver=LIMIT, target_truth_read=False):
        raise ValueError('Missing matching frozen clean predictions')
    if read(root / 'full_iq/complete.json') != dict(receivers=list(TARGET),
            views=list(VIEWS[1:]), per_rx=LIMIT, truth_read=False):
        raise ValueError('Incomplete shared native IQ')
    batch = 64 if method == 'author' else 32
    for rx in TARGET:
        for view in VIEWS:
            name = f'{rx}__{view}__direct.npy'
            if seed == OLD and view == 'clean':
                pred = np.load(old / name, allow_pickle=False)
            else:
                x = native(source, rx, LIMIT) if view == 'clean' else np.load(
                    root / 'full_iq' / f'{rx}-{view}.npy', mmap_mode='r', allow_pickle=False)
                if x.shape != (LIMIT, 8192) or x.dtype != np.complex64:
                    raise ValueError('Invalid native input')
                with torch.no_grad():
                    logits = torch.cat([forward(model, method, x[i:i+batch], 'cuda:0')
                                        for i in range(0, LIMIT, batch)])
                    if logits.shape != (LIMIT, 10) or not torch.isfinite(logits).all():
                        raise ValueError('Malformed blind logits')
                    pred = np.array(logits.argmax(1).tolist(), dtype=np.int16)
            if pred.shape != (LIMIT,) or pred.dtype.kind not in 'iu' or pred.min()<0 or pred.max()>=10:
                raise ValueError('Malformed prediction')
            np.save(out / name, pred, allow_pickle=False)
        print('BLIND_RX', row, rx, flush=True)
    write(out / 'source.json', record)
    write(out / 'resolved_config.json', rc)
    write(out / 'complete.json', dict(status='PREDICTIONS_FROZEN', seed=seed, method=method,
          views=VIEWS, receivers=TARGET, per_receiver=LIMIT, target_truth_read=False, reused_clean=seed==OLD))


def slots():
    def query(fields):
        return subprocess.check_output(['nvidia-smi', fields, '--format=csv,noheader,nounits'],
                                       text=True).splitlines()
    processes = Counter()
    contexts = Counter()
    for line in query('--query-compute-apps=gpu_uuid,process_name'):
        uuid, name = line.split(',', 1)
        contexts[uuid] += 1
        # MATLAB batch simulation jobs occupy GPU memory but are not training workers.
        if Path(name.strip()).name != 'MATLAB':
            processes[uuid] += 1
    rows = [line.replace(' ', '').split(',') for line in query(
        '--query-gpu=index,uuid,memory.free,utilization.gpu')]
    return sorted([(int(i), int(mb), int(busy)) for i, uuid, mb, busy in rows
                   if processes[uuid] < 2 and contexts[uuid] < 8],
                  key=lambda x: (-x[1], x[2]))


def job_config(rt, method, seed, kind, free):
    ref = rt['refs'][method]
    cfg = dict(ref['training'], seed=seed, method=method, run_root=rt['run_root'],
               run_id=RUN, code_commit=rt['code_commit'], satellite_root=rt['satellite_root'])
    if kind == 'train':
        cfg['gpu_memory_fraction'] = {'sdg': .22, 'riei': .24, 'drift': .19,
                                      'ibrff': .13, 'author': .12}[method]
        if method == 'riei' and free >= 13900:
            cfg.update(riei_activation_checkpoint=False, gpu_memory_fraction=.49)
    if seed == OLD:
        cfg.update(parent_root=ref['root'], parent_commit=ref['commit'], parent_epoch=ref['epoch'])
    if kind == 'predict':
        cfg.update(target_root=rt['target_root'])
    validate_job(cfg, kind)
    return cfg


def launch(root, kind, config, gpu=None):
    suffix = '' if kind == 'cache' else '-' + row_name(config['method'], config['seed'])
    name = kind + suffix
    cfg = root / 'configs' / (name + '.json')
    write(cfg, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
    with (root / 'logs' / (name + '.log')).open('x') as log:
        p = subprocess.Popen([sys.executable, '-u', '-m', MODULE, kind, str(cfg)],
                             env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    print('START', name, p.pid, gpu, flush=True)
    return p


def dispatch(rt):
    root = Path(rt['run_root'])
    if root.name != RUN or rt['run_id'] != RUN or root.parent.name != 'runs' or Path.cwd() != Path(rt['release_root']):
        raise ValueError('Unexpected run or checkout')
    root.mkdir(exist_ok=False)
    (root / 'logs').mkdir()
    state = root / 'state.json'
    write(state, dict(status='SOURCE_SMOKE'))
    if launch(root, 'smoke', job_config(rt, 'riei', OLD, 'smoke', 0)).wait():
        write(state, dict(status='FAILED', error='source smoke'), state=True)
        raise RuntimeError('Source smoke failed')
    sat = Path(rt['satellite_root'])
    for name in ('satellite_source.json', 'L_s_satellite_raw.npy'):
        (root / name).symlink_to(sat / name)
    builder = launch(root, 'cache', dict(run_root=str(root), target_root=rt['target_root']))
    queue = [('train', method, seed) for method in METHODS for seed in SEEDS if seed != OLD]
    frozen = [(method, OLD) for method in METHODS]
    active, complete, errors = {}, [], []
    ready = False
    while queue or active or not ready:
        if not ready and builder.poll() is not None:
            if builder.returncode:
                errors.append('cache')
            else:
                ready = True
                queue.extend(('predict', m, OLD) for m in METHODS)
                queue[:0] = [('predict', m, s) for m, s in frozen if s != OLD]
        for gpu, (p, kind, method, seed, free) in list(active.items()):
            if p.poll() is None:
                continue
            del active[gpu]
            if p.returncode:
                errors.append([kind, method, seed, p.returncode])
            elif kind == 'train':
                frozen.append((method, seed))
                if ready:
                    queue.insert(0, ('predict', method, seed))
            else:
                complete.append(row_name(method, seed))
        if errors and not active:
            break
        for gpu, free, busy in slots() if queue and not errors else []:
            if gpu in active:
                continue
            job = next((j for j in queue if free >= (MIN_FREE[j[1]] if j[0]=='train' else 3100)), None)
            if job is None:
                continue
            queue.remove(job)
            kind, method, seed = job
            config = job_config(rt, method, seed, kind, free)
            active[gpu] = (launch(root, kind, config, gpu), kind, method, seed, free)
        status = 'DRAINING_AFTER_ERROR' if errors else 'RUNNING'
        write(state, dict(status=status, cache_ready=ready, cache_pid=builder.pid, errors=errors,
              queue=queue, frozen=frozen, completed=complete, active={
              gpu: [p.pid, kind, method, seed, free] for gpu,(p, kind, method, seed, free) in active.items()}), state=True)
        if queue or active or not ready:
            time.sleep(12)
    ok = not errors and len(complete) == len(SEEDS)*len(METHODS)
    write(state, dict(status='PREDICTIONS_FROZEN' if ok else 'FAILED',
          completed=complete, errors=errors, frozen=frozen, queue=queue, active={}), state=True)
    if not ok:
        raise RuntimeError(errors)


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit
    ctx = read(context)
    root = Path(repo)
    project = ctx['project']
    refs = read(Path(__file__).with_name('five_recipes.json'))
    src = refs['riei']['training']['source_root']
    sat = refs['riei']['training']['satellite_root']
    checks = [src, sat+'/L_s_satellite_raw.npy', ctx['ibrff_model_root'], ctx['sdg_model_root']]
    checks.extend(ref['checkpoint'] for ref in refs.values())
    rt = dict(project=project, python=ctx['python'], frozen_sources={}, external_releases=checks,
              code_commit=release_commit(root), run_id=RUN, runner=MODULE,
              run_root=f'{project}/runs/{RUN}', release_root=f'{project}/releases/{RUN}-release',
              satellite_root=sat, refs=refs, target_root=src.removesuffix('/source')+'/target')
    release(root, Path(output), rt, ssh_config)


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'publish':
        publish(*sys.argv[2:])
    else:
        job = read(sys.argv[2])
        if action in ('dispatch', 'cache'):
            {'dispatch': dispatch, 'cache': cache}[action](job)
        else:
            validate_job(job, action)
            configure(job)
            {'smoke': smoke, 'train': fit, 'predict': predict}[action](job)
