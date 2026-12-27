"""Read-only, post-score diagnostics for one joint run on the historical WiSig panel."""
import json
import sys
from pathlib import Path

import numpy as np
from experiments.osr.pamf_fingerprint import ARMS, FEATURES, components
from experiments.pamf_phase2_practical.io import read, require


def feature_stats(state, n):
    pieces = components(state.reshape(n*5, *state.shape[-2:]))
    kernels = {}
    for name, x in zip(['native','head','residual','sig0','sig1','sig2','pa'],pieces,strict=True):
        x = x - x.mean(0)
        k = x @ x.T
        kernels[name] = k
    result = []
    for name, k in kernels.items():
        a = k.reshape(n,5,n,5)
        moment = np.trace(k)
        between = 5*np.trace(a.mean((1,3)))
        result.append(dict(n=n,feature=name,participation_ratio=float(moment**2/(k*k).sum()),
            within_fraction=float(1-between/moment),
            **{f'cka_{key}':float((k*g).sum()/np.sqrt((k*k).sum()*(g*g).sum()))
               for key,g in kernels.items()}))
    return result


def audit(cfg):
    runs = Path.cwd().parents[1]/'runs'
    root = runs/cfg['run_id']
    refs = [runs/f'20261226-phase2-osr-continual-wisig-s2026092701-r{i}' for i in range(114,124)]
    for folder in [root,*refs]:
        status = read(folder/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
                and status['queries']==1728 and status['candidate_conditioned'], 'Unpaired run')
    truth = read(runs/cfg['reference_run']/'private/truth.json')
    ids, y, days = [np.array([r[k] for r in truth['queries']]) for k in ('id','y','day')]
    persistent = y >= 26
    rows, stats, ranking = [], [], []
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def align(f):
            require(str(f['split'])==sid and np.array_equal(f['ids'],ids)
                    and f['names'].tolist()==truth['roster'][:n],'Mismatched panel')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as f:
            align(f)
            require(str(f['arm'])=='neighbor','Unexpected classifier')
            p = f['y']
        with np.load(root/'osr'/f'state-{n}.npz') as f:
            stats.extend(feature_stats(f['support'], n))
        with np.load(root/'osr'/f'pred-{n}.npz') as f:
            align(f)
            require(tuple(f['arms'])==ARMS, 'Unmatched system')
            scores = f['score']
            z = f['predictive'][:,6:]
        matched = [scores[:,4:6]]
        for ref in refs:
            with np.load(ref/'osr'/f'pred-{n}.npz') as f:
                align(f)
                require(tuple(f['arms'][4:6])==('exact_offset','linear_link') and
                        np.array_equal(f['score'][:,4:6]>=0,scores[:,4:6]>=0),
                        'R67/R99 decisions differ')
                matched.append(f['score'][:,6:8])
        hist = np.column_stack(matched[:-1])
        require(hist.shape==(1728,20),'Expected twenty historical scores')
        persistent &= (hist>=0).all(1)
        hit, unknown = p==y, y>=n
        denied, accepted = (hist<0).all(1), (hist>=0).all(1)
        for name, a in [('R123',matched[-1][:,1]>=0)]+[(key,scores[:,j]>=0) for j,key in enumerate(ARMS[5:],5)]:
            count = lambda mask:int(mask.sum())
            rows.append(dict(n=n,arm=name,missed=count(hit&denied),recovered=count(hit&denied&a),
                kept=count(hit&accepted),lost=count(hit&accepted&~a),
                confused=count(unknown&accepted),prevented=count(unknown&accepted&~a),
                introduced=count(unknown&denied&a),persistent=count(persistent),
                blocked_now=count(persistent&~a),correct=count(hit&a),
                wrong=count(~unknown&~hit&a),false_accept=count(unknown&a)))
        for j,key in enumerate(FEATURES):
            for tx in range(n):
                for d in np.unique(days):
                    mask = (y==tx)&(days==d)
                    if mask.any():
                        x = z[mask,j]
                        ranking.append(dict(n=n,feature=key,tx=tx,day=str(d),count=int(mask.sum()),
                            hits=int((x.argmax(1)==tx).sum()),r88_hits=int((p[mask]==tx).sum()),
                            gain=float((x[:,tx]-np.delete(x,tx,axis=1).max(1)).mean())))
    return dict(common=rows,support_geometry=stats,transfer_day=ranking)


if __name__=='__main__':
    print(json.dumps(audit(read(sys.argv[1])), allow_nan=False))
