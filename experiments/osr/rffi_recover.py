"""Score all eight frozen satellite models in a separate CPU-only process."""
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import torch

from experiments.pamf_phase2_practical.io import read, require, write
from .predict import check, take
from .rffi_compare import check_query, load_model, export_prediction
from experiments.pamf_phase2_practical.fast_transfer import to_tensor


def verify_inventory(c, records):
    expected = [(n,method,sid) for n,sid in zip(c['stages'],c['splits'],strict=True)
                for method in ('cpar','jr')]
    require([(r['classes'],r['method'],r['split']) for r in records]==expected,'Incomplete frozen run')
    for r in records:
        m = r['method']
        require(min(r['sat_exposure'])>0 and sum(r['sat_exposure'])==c[m]['steps']*(
                5*r['classes'] if m=='cpar' else c['jr']['batch']),'Missing satellite training')


@torch.no_grad()
def run(config):
    torch.set_num_threads(1)
    c = read(config)
    home = Path.cwd().parents[1]
    root = home/'runs'/c['run_id']
    require(Path.cwd().name==c['run_id']+'-release' and root.is_dir(),'Wrong output')
    original = read('configs/rffi_compare.json')
    require(c==dict(original,run_id=c['run_id'],frozen_run=original['run_id']),'Changed training or scoring config')
    source = home/'runs'/original['run_id']/'osr'
    records = read(source/'frozen.json')
    verify_inventory(c,records)
    out = root/'osr'
    out.mkdir()
    write(root/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run_id=c['run_id']))
    print('CPU_RECOVERY',os.getpid(),Path.cwd(),sys.argv,flush=True)
    cap = home/'runs'/c['aligned_run']/'open_capsule'
    check(read(cap/'manifest.json'),c)
    ids, names, models = [], [], []
    probe = torch.randn(2,2,256,generator=torch.Generator().manual_seed(42))
    for rec in records:
        n, method = rec['classes'],rec['method']
        if n>len(names):
            with np.load(cap/(rec['split']+'.npz'),allow_pickle=False) as batch:
                add, tx, _ = take(batch,c,rec['split'],len(names),n,ids)
            ids.extend(add)
            names.extend(tx)
        require(rec['names']==names and len(set(names))==n,'Wrong model prefix')
        state = torch.load(source/f'{method}-{n}.pt',map_location='cpu',weights_only=True)
        require(float(state['tau'])==rec['tau'],'Wrong threshold')
        infer = load_model(state,n,method,'cpu')
        y,s = infer(probe)
        require(s.shape==(2,n) and torch.isfinite(s).all(),'Invalid no-query probe')
        costs = []
        for _ in range(10):
            start = perf_counter()
            infer(probe[:1])
            costs.append(1000*(perf_counter()-start))
        rec['b1_median_ms'] = float(np.median(costs))
        models.append(infer)
        print('CPU_NO_QUERY_PASS',n,method,flush=True)
    with np.load(cap/'query.npz',allow_pickle=False) as batch:
        check_query(batch,ids)
        qids = batch['ids']
        query = to_tensor(batch['iq'],'cpu',np.float32)
    for rec,infer in zip(records,models,strict=True):
        n,method = rec['classes'],rec['method']
        start = perf_counter()
        preds, margins = zip(*(infer(x) for x in query.split(32)))
        y,s = export_prediction(torch.cat(preds),torch.cat(margins))
        rec.update(query_count=len(y),query_s=perf_counter()-start)
        require(s.shape==(len(qids),n) and np.isfinite(s).all(),'Missing distances')
        with (out/f'{method}-{n}.npz').open('xb') as f:
            np.savez(f,ids=qids,names=rec['names'],split=rec['split'],native=y,margins=s)
        print('PREDICTED_CPU',method,n,len(y),rec['query_s'],flush=True)
    write(out/'complete.json',dict(config=c,records=records,torch=str(torch.__version__),
          truth_read=False,query_fit=False,gpu=None,device='CPU FP32 one thread',source=original['run_id']))
    subprocess.run([sys.executable,'-u','-m','experiments.osr.rffi_score',config],check=True)


if __name__=='__main__':
    run(sys.argv[1])
