"""Frozen six-block PAMF, native Full LoRa test."""
from pathlib import Path
import os
import sys
import time
import subprocess
import numpy as np
from .five_direct import SEEDS, TARGET, VIEWS, LIMIT, slots, read, write, RUN as PRIOR

RUN = '20261213-phase1-lora-pamf18-direct-m3-r01'
MOD = 'experiments.pamf_lora_main.pamf18_six'



def declaration(seed):
    return dict(seed=seed, method='full_lr_strong', views=list(VIEWS), receivers=list(TARGET),
                per_receiver=LIMIT, target_truth_read=False, reused_clean=True, status='PREDICTIONS_FROZEN')


def validate(a, seed, name):
    if (seed not in SEEDS or a['row'] != name or a['seed'] != seed or a['parameters'] != 233633
            or a['steps'] != 9856 or a['frozen']['epoch'] != 108 or a['status'] != 'SOURCE_FROZEN'
            or a['U_truth_reads'] or a['target_reads']):
        raise ValueError('Not the designated source-frozen PAMF')


def worker(rt, seed, smoke=False):
    import torch
    import experiments.pamf_lora_main as package
    # Use the original reader implementation with all three backbone seeds.
    package.__path__.insert(0, rt['reader_release']+'/experiments/pamf_lora_main')
    from . import wisig_w24 as w
    w.activate(rt)
    root = Path(rt['run_root'])
    row = f'pamf-{seed}'
    ref = rt['refs'][str(seed)]
    name = ref['method']
    origin = root.parent/ref['run_id']
    folder = origin/'F'/name
    meta = read(folder/'complete.json')
    validate(meta,seed,name)
    if w.BACKBONE_SEEDS[seed] != ref['backbone_seed']:
        raise ValueError('Wrong backbone seed')
    model = w.Reader('cuda:0',seed=seed).eval()
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda:0',weights_only=True),strict=True)
    with np.load(folder/'normalization.npz',allow_pickle=False) as p:
        stats = p['median'],p['scale']

    @torch.no_grad()
    def infer(x):
        a = w.dsp.encode(w.dsp.aperture(x),'full')
        q = model(w.tensor(w.dsp.normalize(a,stats),'cuda:0'))[0]
        if q.shape != (len(x),10) or not torch.isfinite(q).all():
            raise ValueError('Invalid logits')
        return q.argmax(1)

    if smoke:
        source=Path(rt['source_root'])
        infer(w.native(source,'L_s',w.source_contract(source)['counts']['L_s'])[:4])
        print('PASS source only',seed,flush=True)
        return
    cache = root.parent / PRIOR / 'full_iq'
    if read(cache/'complete.json') != dict(receivers=list(TARGET), views=list(VIEWS[1:]),
                                           per_rx=LIMIT, truth_read=False):
        raise ValueError('Incomplete Full IQ')
    clean = origin/'predictions'/name
    if read(clean/'complete.json') != dict(status='PREDICTIONS_FROZEN', method=name,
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
                pred = np.asarray(torch.cat([infer(x[i:i+128])
                    for i in range(0,LIMIT,128)]).tolist(), dtype=np.int16)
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
    while not (available := [g for g,mb,_ in slots() if mb>=5200]):
        time.sleep(12)
    subprocess.run([sys.executable,'-u','-m',MOD,'smoke',path,str(SEEDS[1])],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(available[0])),check=True)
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
            row = f'pamf-{seed}'
            dest = out/f'scores-{row}.json'
            if dest.exists():
                continue
            path = receive_row(conn,folder,out,row)
            if read(path/'complete.json') != declaration(seed):
                raise ValueError('Row not frozen')
            pred = np.stack([np.stack([checked(np.load(path/f'{rx}__{v}__direct.npy',allow_pickle=False))
                for rx in TARGET]) for v in VIEWS])
            result = score(pred,dataset,out,'full_lr_strong',seed)
            result.update(run_id=RUN,source=read(path/'source.json'))
            if result['views']['clean']['correct'] != read(out.parent/'prior_clean.json')[str(seed)]:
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
    elif action in ('smoke','predict'):
        worker(read(path),int(sys.argv[3]),action=='smoke')
    elif action=='collect':
        collect(Path(path),Path(sys.argv[3]))
