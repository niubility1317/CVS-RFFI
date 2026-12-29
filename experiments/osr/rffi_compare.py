"""Support-only models. Freeze all prefixes before opening the blind query table."""
import os
import subprocess
import sys
from time import perf_counter
import numpy as np
import torch

from experiments.pamf_phase2_practical.io import read, require, write
from experiments.pamf_phase2_practical.fast_transfer import to_numpy, to_tensor
from .rffi_models import CPAR, fit_cpar, fit_jr, jr_models, encode, distance, spectrum


def check_query(q, prior):
    require(set(q)=={'ids','iq'} and q['iq'].shape==(1728,2,256)
            and q['ids'].shape==(1728,) and len(set(q['ids']))==1728
            and not set(q['ids']).intersection(prior), 'Invalid blind query or ID overlap')


def export_prediction(y, scores):
    # The N607 Torch 2.1 / NumPy 2.2 native output bridge can segfault.
    return to_numpy(y,np.int64), to_numpy(scores,np.float32)


def load_model(state, n, method, device):
    if method=='cpar':
        net = CPAR().to(device)
        net.load_state_dict(state['model'])
        net.eval()

        def infer(x):
            d = distance(encode(net,x), state['center'], state['scale'])
            return d.argmin(1), state['tau'] - d
    else:
        head, net = jr_models(n,device)
        head.load_state_dict(state['rffp'])
        net.load_state_dict(state['sia'])
        head.eval()
        net.eval()
        bank = net(state['db'])

        def infer(x):
            spec = spectrum(x)
            p = encode(head,spec).argmax(1)
            d = (encode(net,spec)[:,None] - bank[None]).norm(dim=2)
            return p, state['tau'] - d
    return infer


def run(path, config):
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from .predict import take, check
    c, rt, root = runtime(config)
    require(path=='osr','Wrong worker')
    dest = root/path
    dest.mkdir()
    cap = root.parent/c['aligned_run']/'open_capsule'
    check(read(cap/'manifest.json'), c)
    # Probe the actual frozen parent behind the R88 nominations, no query.
    _freeze(c,rt)
    torch.cuda.empty_cache()
    subprocess.run([sys.executable,'-u','-m','experiments.osr.rffi_satellite',config],check=True)
    names, ids, blocks, records, overlays = [], [], [], [], []
    for n, sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as batch:
            added, tx, iq = take(batch,c,sid,len(names),n,ids)
        names.extend(tx)
        ids.extend(added)
        require(names[:6]==rt['old_classes'] and len(set(names))==n, 'Class order mismatch')
        blocks.append(iq)
        with np.load(root/'satellite'/f'support-{n}.npz',allow_pickle=False) as sat:
            require(sat['ids'].tolist()==added and sat['iq'].shape==(len(added),6,2,256)
                    and np.isfinite(sat['iq']).all(),'Satellite pairing mismatch')
            overlays.append(sat['iq'])
        views = torch.tensor(np.concatenate(overlays),device='cuda',dtype=torch.float32)
        x = torch.tensor(np.concatenate(blocks),device='cuda',dtype=torch.float32)
        for method, fit in [('cpar',fit_cpar),('jr',fit_jr)]:
            torch.manual_seed(c['seed'])
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            state = fit(x,n,c[method],views,c['satellite']['weight'])
            exposure = state.pop('sat_exposure')
            require(sum(exposure)==c[method]['steps']*(n*5 if method=='cpar' else c['jr']['batch'])
                    and min(exposure)>0,'Satellite training coverage incomplete')
            tau = float(state['tau'])
            require(np.isfinite(tau), 'Invalid threshold')
            elapsed = perf_counter()-start
            model_file = dest/f'{method}-{n}.pt'
            with model_file.open('xb') as f:
                torch.save(state,f)
            del state
            records.append(dict(classes=n,split=sid,method=method,names=names.copy(),
                                tau=tau,fit_s=elapsed,state_bytes=model_file.stat().st_size,sat_exposure=exposure,
                                peak_mib=torch.cuda.max_memory_reserved()/2**20))
            print('FROZEN',method,n,elapsed,tau,records[-1]['peak_mib'],flush=True)
            torch.cuda.empty_cache()
    write(dest/'frozen.json',records)
    with np.load(cap/'query.npz',allow_pickle=False) as q:
        check_query(q,ids)
        qids = q['ids']
        query = to_tensor(q['iq'],'cuda',np.float32)
    with torch.inference_mode():
        for rec in records:
            n, method = rec['classes'], rec['method']
            state = torch.load(dest/f'{method}-{n}.pt',map_location='cuda',weights_only=True)
            infer = load_model(state,n,method,'cuda')
            probe = torch.zeros_like(query[:1])
            costs = []
            for _ in range(12):
                torch.cuda.synchronize()
                start = perf_counter()
                infer(probe)
                torch.cuda.synchronize()
                costs.append(1000*(perf_counter()-start))
            start = perf_counter()
            y, scores = infer(query)
            y, scores = export_prediction(y,scores)
            rec.update(query_count=len(qids),query_s=perf_counter()-start,
                       b1_median_ms=float(np.median(costs[2:])))
            require(scores.shape==(len(qids),n) and np.isfinite(scores).all(),'Invalid distances')
            with (dest/f'{method}-{n}.npz').open('xb') as f:
                np.savez(f, ids=qids,names=rec['names'],split=rec['split'],native=y,margins=scores)
            del state, infer
            print('PREDICTED',method,n,len(qids),flush=True)
    write(dest/'complete.json',dict(records=records,query_fit=False,truth_read=False,
          gpu=os.environ['CUDA_VISIBLE_DEVICES'],config=c,torch=str(torch.__version__)))


if __name__=='__main__':
    run(*sys.argv[1:])
