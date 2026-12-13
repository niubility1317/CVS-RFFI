"""Supplement the paired LoRa table with frozen, phase-aligned STAR B."""
from pathlib import Path
import os
import sys
import time
import subprocess
import numpy as np
from .five_direct import SEEDS, TARGET, VIEWS, LIMIT, slots, read, write, RUN as PRIOR

RUN = '20261213-phase1-lora-star-direct-m3-r01'
MOD = 'experiments.pamf_lora_main.star_direct_six'


def parent(seed):
    if seed not in SEEDS:
        raise ValueError('Unregistered STAR seed')
    return f'20261213-phase1-lora-star8192-aligned-e200-pl095-s{seed}-r01'


def declaration(seed):
    return dict(seed=seed, method='star_b_aligned', views=list(VIEWS), receivers=list(TARGET),
                per_receiver=LIMIT, target_truth_read=False, reused_clean=True, status='PREDICTIONS_FROZEN')


def validate(c, seed, source):
    if (c['run_id'] != parent(seed) or c['seed'] != seed or c['method'] != 'star_b'
            or c['source_root'] != source or c['input_samples'] != 8192
            or c['star_iq_mode'] != 'phase_aligned' or c['star_fft_mode'] != 'per_chirp_relative_128'
            or c['star_encoding_samples'] != 9216 or c['star_pseudo_threshold'] != .95
            or c['star_eval_precision'] != 'fp32' or not c['star_paired_labeled']):
        raise ValueError('Incorrect STAR recipe')


def worker(rt, seed, smoke=False):
    import torch
    from . import native_iq_train as train, native_iq_models as models, ra_author_pl as base
    from . import star_b_iq8192_compact as compact
    from .full_packet_views import native, source_contract
    from experiments.star_pamf_practical import training as star
    root = Path(rt['run_root'])
    row = f'star_b-{seed}'
    origin = root.parent / parent(seed)
    folder = origin/'F'/row
    cfg, meta = read(folder/'resolved_config.json'), read(folder/'complete.json')
    validate(cfg, seed, rt['source_root'])
    if (meta['status'] != 'SOURCE_FROZEN' or meta['checkpoint'] != 'stage1.pt'
            or cfg['code_commit'] != rt['commits'][str(seed)]):
        raise ValueError('Unknown checkpoint provenance')
    base._numerics()
    compact.configure(aligned=True)
    device = 'cpu' if smoke else 'cuda:0'
    if not smoke:
        torch.cuda.set_per_process_memory_fraction(.18, 0)
    saved = base._load(folder/'stage1.pt', 'cpu')
    for a in (meta, saved):
        if (a['seed'] != seed or a['epoch'] != 200 or a['method'] != 'star_b'
                or a['target_reads'] or a['U_truth_reads']):
            raise ValueError('Invalid frozen model')
    model = models.build('star_b', cfg).to(device).eval()
    model.load_state_dict(saved['state_dict'], strict=True)

    @torch.no_grad()
    def infer(x, bank):
        iq = train.sample_iq(x, slice(None), 'star_b', device)
        y = star.forward(model, iq, bank=bank, stochastic=False)[1]
        if y.shape != (len(x), 10) or not torch.isfinite(y).all():
            raise ValueError('Invalid logits')
        return y.argmax(1)

    if smoke:
        source = Path(rt['source_root'])
        x = native(source, 'L_s', source_contract(source)['counts']['L_s'])[:4]
        for bank in ('clean','sg'):
            infer(x, bank)
        print('PASS source only', seed, flush=True)
        return
    cache = root.parent / PRIOR / 'full_iq'
    if read(cache/'complete.json') != dict(receivers=list(TARGET), views=list(VIEWS[1:]),
                                           per_rx=LIMIT, truth_read=False):
        raise ValueError('Incomplete Full IQ')
    clean = origin/'predictions'/row
    if read(clean/'complete.json') != dict(status='PREDICTIONS_FROZEN', variant='star_b',
            seed=seed, views=['clean'], receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False):
        raise ValueError('Clean row mismatch')
    out = root/'predictions'/row
    out.mkdir(parents=True, exist_ok=False)
    for rx in TARGET:
        for v in VIEWS:
            name = f'{rx}__{v}__direct.npy'
            if v == 'clean':
                pred = np.load(clean/name, allow_pickle=False)
            else:
                x = np.load(cache/f'{rx}-{v}.npy', mmap_mode='r', allow_pickle=False)
                if x.shape != (LIMIT,8192) or x.dtype != np.complex64:
                    raise ValueError('Expected full 8192 IQ')
                pred = np.asarray(torch.cat([infer(x[i:i+32], 'sg')
                    for i in range(0,LIMIT,32)]).tolist(), dtype=np.int16)
            if pred.shape != (LIMIT,) or pred.dtype.kind not in 'iu' or pred.min()<0 or pred.max()>=10:
                raise ValueError('Malformed predictions')
            np.save(out/name, pred, allow_pickle=False)
        print('BLIND_RX', seed, rx, flush=True)
    write(out/'source.json', meta)
    write(out/'complete.json', declaration(seed))


def dispatch(rt, path):
    root = Path(rt['run_root'])
    if root.name != RUN or root.parent.name != 'runs' or Path.cwd()!=Path(rt['release_root']):
        raise ValueError('Run path mismatch')
    root.mkdir()
    (root/'logs').mkdir()
    state = root/'state.json'
    write(state, dict(status='SOURCE_SMOKE'))
    worker(rt, SEEDS[1], True)
    running, pending, done, failed = {}, list(SEEDS), [], []
    while pending or running:
        for gpu,(seed,p) in list(running.items()):
            if p.poll() is not None:
                (done if p.returncode==0 else failed).append(seed)
                del running[gpu]
        for gpu, free, _ in slots() if pending and not failed else []:
            if gpu in running or free<5200 or not pending:
                continue
            seed = pending.pop(0)
            with (root/'logs'/f'{seed}.log').open('x') as f:
                p = subprocess.Popen([sys.executable,'-u','-m',MOD,'predict',path,str(seed)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OPENBLAS_NUM_THREADS='1'),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            running[gpu] = seed,p
            print('START',gpu,free,seed,p.pid,flush=True)
        write(state,dict(status='FAILED' if failed else ('PREDICTIONS_FROZEN' if len(done)==3 else 'RUNNING'),
            active={g:[s,p.pid] for g,(s,p) in running.items()},completed=done,errors=failed),state=True)
        if failed and not running:
            raise RuntimeError(failed)
        if running or pending:
            time.sleep(8)


def collect(workspace, dataset):
    from .ra_author_pl_delivery import receive_row, _ssh_program, _quiet_child_options
    from .five_score import checked, score
    base = workspace/'local_artifacts'
    out = base/RUN/'readout'
    out.mkdir(parents=True,exist_ok=True)
    folder = read(out.parent/'release/submit.json')['run_root']
    if Path(folder).name != RUN:
        raise ValueError('Incorrect run')
    conn = [_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T','-o','BatchMode=yes',
            '-o','ConnectTimeout=10','N607']
    while True:
        import json
        state = json.loads(subprocess.check_output([*conn, f'cat {folder}/state.json'],
            timeout=25, **_quiet_child_options()))
        for seed in state.get('completed',[]):
            row = f'star_b-{seed}'
            dest = out/f'scores-{row}.json'
            if dest.exists():
                continue
            path = receive_row(conn,folder,out,row)
            if read(path/'complete.json') != declaration(seed):
                raise ValueError('Row not frozen')
            pred = np.stack([np.stack([checked(np.load(path/f'{rx}__{v}__direct.npy',allow_pickle=False))
                for rx in TARGET]) for v in VIEWS])
            result = score(pred,dataset,out,'star_b_aligned',seed)
            result.update(run_id=RUN,source=read(path/'source.json'))
            if result['views']['clean']['correct'] != read(base/parent(seed)/'readout'/dest.name)['correct']:
                raise ValueError('Original clean differs')
            write(dest,result)
            print('SCORED',seed,result['clean'],result['six'],result['six_f1'],flush=True)
        if state['status']=='FAILED':
            raise RuntimeError(state)
        if state['status']=='PREDICTIONS_FROZEN' and sorted(state['completed'])==list(SEEDS):
            return
        time.sleep(15)


if __name__=='__main__':
    action,path = sys.argv[1:3]
    if action=='dispatch':
        dispatch(read(path),path)
    elif action=='predict':
        worker(read(path),int(sys.argv[3]))
    elif action=='collect':
        collect(Path(path),Path(sys.argv[3]))
