"""Source-only protocol. Build, predict and score are separate processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.stats import rankdata



def save(path, **data):
    with path.open('xb') as f:
        np.savez(f, **data)


def write(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def build(root, cfg):
    for name, entry in cfg['devices'].items():
        path = Path(entry['root'])
        rng = np.random.default_rng(cfg['seed'])
        n = entry['count']
        target = root/name
        target.mkdir()
        lora = name=='lora'
        with np.load(path/('L_s_metadata.npz' if lora else 'metadata.npz'), allow_pickle=False) as meta:
            tx, rx, day = (meta[k] for k in ('y','rx_i','day_i'))
            if lora:
                ids = meta['ids']
                c = json.loads((path/'contract.json').read_text())
                assert c['protocol']=='lora_full_packets_v1' and c['input_fs']==1000000
                assert c['source_only'] and np.array_equal(ids, c['role_ids']['L_s'])
                x = np.load(path/'L_s_packets.npy', mmap_mode='r')
                assert x.shape==(2800, 8192) and np.iscomplexobj(x)
            else:
                c = json.loads((path/'manifest.json').read_text())
                assert c['role']=='L' and c['source_only'] and c['all_new_IQ_satellite']
                assert c['run_id']=='20261029-phase3-star-representation-s2026092701-r01'
                assert c['code_commit']=='d319e3196f90113045a4f4f0958eeffe497f8785'
                ids = np.load(path/'ids.npy', allow_pickle=False)
                raw = np.load(path/'received.npy', mmap_mode='r')
                assert raw.shape==(6300, 2, 256)
                x = raw[:, 0]+1j*raw[:, 1]
        assert len(set(ids))==len(tx)==len(x) and set(tx)==set(range(n))
        order = rng.permutation(n)
        for r in entry['r']:
            d = target/str(r)
            d.mkdir()
            enrollment, evaluation = [], []
            for label in order:
                def sample(t):
                    return rng.permutation(np.flatnonzero((tx==label)&(rx==r)&(day==t)))
                if lora:
                    rows = sample(0)
                    assert len(rows)==56
                    enrollment.extend(rows[:5])
                    evaluation.extend(rows[5:45])
                else:
                    enrollment.extend(sample(1)[:5])
                    evaluation.extend(np.r_[sample(2)[:20], sample(3)[:20]])
            assert len(set(enrollment+evaluation))==45*n
            a = 0
            for b in entry['stages']:
                k = np.asarray(enrollment[5*a:5*b])
                save(d/f'batch-{b}.npz', ids=ids[k], names=order[a:b], iq=x[k].reshape(b-a, 5, -1),
                     split=f"{entry['capsule']}-{r}-{b}")
                a = b
            ix = rng.permutation(evaluation)
            opaque = rng.permutation(len(ix))
            save(d/'probe.npz', ids=opaque, iq=x[ix], capsule=entry['capsule'])
            save(d/'private.npz', ids=opaque, y=tx[ix], day=day[ix], physical=ids[ix], order=order)
        print('BUILT', name, entry['capsule'], entry['r'], flush=True)


def predict(root, cfg):
    cyclic = cfg.get('feature')=='cycles'
    if cyclic:
        from .cycles import ARMS, PRIMARY, State, register, feature
        from .frames import distances
    elif 'control' in cfg:
        from .frame_margin import ARMS, PRIMARY, State, register
        from .frames import feature
    else:
        from .frames import ARMS, PRIMARY, State, register, feature
    for name, entry in cfg['devices'].items():
        base = root/name
        # Test the feature and standalone reload path before opening any probes.
        states, inputs = {}, {}
        for n in entry['stages']:
            models = {}
            for r in entry['r']:
                folder = base/str(r)
                state = states.get(r)
                previous = 0 if state is None else len(state.names)
                tic = perf_counter()
                with np.load(folder/f'batch-{n}.npz', allow_pickle=False) as b:
                    assert str(b['split'])==f"{entry['capsule']}-{r}-{n}"
                    iq = b['iq']
                    state = register(b['names'].tolist(), b['ids'].tolist(), iq, state)
                assert len(state.names)==n and len(iq)==n-previous and state.length==entry['length']
                fit = perf_counter()-tic
                out = folder/f'state-{n}.npz'
                state.save(out)
                state = State.load(out)
                assert np.isfinite(state.verify_one(iq[0, 0])['margin'])
                if previous == 0:
                    print('REAL_SUPPORT_SMOKE', name, r, flush=True)
                t = []
                for _ in range(12):
                    tic = perf_counter()
                    state.verify_one(iq[0, 0])
                    t.append(1000*(perf_counter()-tic))
                states[r] = state
                models[r,n] = (state, fit, t[2:], out.stat().st_size)
            for q in entry['r']:
                folder = base/str(q)
                if q not in inputs:
                    with np.load(folder/'probe.npz', allow_pickle=False) as f:
                        assert set(f.files)=={'ids','iq','capsule'} and str(f['capsule'])==entry['capsule']
                        ids, iq = f['ids'], f['iq']
                        assert iq.shape==(40*entry['count'],entry['length']) and len(set(ids))==len(iq)
                    tic = perf_counter()
                    z = np.concatenate([feature(iq[j:j+32]) for j in range(0, len(ids), 32)])
                    extract_time = perf_counter()-tic
                    inputs[q] = ids, z, extract_time
                ids, z, extract_time = inputs[q]
                for (r, _), (state, fit, single, size) in models.items():
                    tic = perf_counter()
                    scores = state.scores(z)
                    elapsed = perf_counter()-tic
                    assert scores.shape==(len(ids), len(ARMS)) and np.isfinite(scores).all()
                    evidence = {}
                    if cyclic:
                        evidence['dist'] = distances(z.astype(float), state.centers, 5)
                    save(folder/f'pred-{r}-{n}.npz', ids=ids, scores=scores, arms=ARMS, names=state.names,
                         fit=fit, b1=np.median(single), p95=np.quantile(single,.95), size=size,
                         extract=extract_time, decision=elapsed, **evidence)
                print('PREDICTED', name, q, n, len(ids), len(models), flush=True)
    write(root/'complete.json', dict(primary=PRIMARY, arms=ARMS, truth_read=False, query_fit=False))


def template_comparison(d, y, names, known):
    # Per-template: an actually registered packet versus an unknown on the SAME template.
    wins, best, nearest = [], [], []
    other = d[~known]
    for j, name in enumerate(names):
        rows = d[y==name]
        truth = rows[:,j,None]
        def rate(z):
            return np.mean((truth<z)+.5*(truth==z))
        wins.append(rate(other[:,j]))
        best.append(rate(other.min(1)))
        nearest.append(rate(np.delete(rows,j,axis=1).min(1,keepdims=True)))
    return dict(single_win=float(np.mean(wins)), gallery_win=float(np.mean(best)),
                true_first=float(np.mean(nearest)))


def score(root, cfg):
    cyclic = cfg.get('feature')=='cycles'
    if cyclic:
        from .cycles import ARMS, State
    elif 'control' in cfg:
        from .frame_margin import ARMS, State
    else:
        from .frames import ARMS, State
    rows, device = [], []
    assert json.loads((root/'complete.json').read_text())['truth_read'] is False
    for name, entry in cfg['devices'].items():
        for q in entry['r']:
            for r in entry['r']:
                for n in entry['stages']:
                    assert (root/name/str(q)/f'pred-{r}-{n}.npz').exists()
    for name, entry in cfg['devices'].items():
        for q in entry['r']:
            folder = root/name/str(q)
            with np.load(folder/'private.npz', allow_pickle=False) as f:
                ids, y, day, physical, order = (f[k] for k in ('ids','y','day','physical','order'))
            assert all((y==c).sum()==40 for c in order)
            for r in entry['r']:
                prior = None
                old = 0
                for n in entry['stages']:
                    state = State.load(root/name/str(r)/f'state-{n}.npz')
                    assert not set(physical).intersection(state.ids)
                    with np.load(folder/f'pred-{r}-{n}.npz',allow_pickle=False) as f:
                        assert np.array_equal(ids, f['ids']) and np.array_equal(order[:n], f['names'])
                        assert f['arms'].tolist()==list(ARMS)
                        s = f['scores']
                        if cyclic:
                            dist = f['dist']
                            assert dist.shape==(len(ids),n,3) and np.isfinite(dist).all()
                        costs = {k:float(f[k]) for k in ('fit','b1','p95','size','extract','decision')}
                    if 'control' in cfg:
                        old_folder = root.parent/cfg['control']/name/str(q)
                        with np.load(old_folder/'private.npz', allow_pickle=False) as a:
                            assert np.array_equal(physical,a['physical']) and np.array_equal(y,a['y'])
                        with np.load(old_folder/f'pred-{r}-{n}.npz', allow_pickle=False) as old_pred:
                            assert np.array_equal(old_pred['ids'],ids)
                            assert np.array_equal(old_pred['names'],order[:n])
                            keep = [j for j, arm in enumerate(ARMS) if arm in old_pred['arms']]
                            if cyclic:
                                baseline = old_pred['scores'][:,old_pred['arms'].tolist().index('centered_balanced')]
                            else:
                                assert len(keep)==6
                                indices = [old_pred['arms'].tolist().index(ARMS[j]) for j in keep]
                                np.testing.assert_array_equal(old_pred['scores'][:,indices], s[:,keep])
                    fixed = np.isin(y,order[entry['stages'][-1]:])
                    known, batch = np.isin(y,order[:n]), np.isin(y,order[old:n])
                    accept = s>=0
                    for i, arm in enumerate(ARMS):
                        meta = dict(dataset=name,enroll_rx=r,probe_rx=q,scope='same' if q==r else 'cross',
                                    n=n,arm=arm)
                        a = accept[:, i]
                        def rate(mask):
                            return float(a[mask].mean())
                        auc = (rankdata(s[:,i])[known].mean()-(known.sum()+1)/2)/(~known).sum()
                        diag = {}
                        if cyclic:
                            on = baseline>=0
                            diag = dict(known_won=int((known & a & ~on).sum()),
                                        known_lost=int((known & ~a & on).sum()),
                                        unknown_saved=int((~known & ~a & on).sum()),
                                        unknown_lost=int((~known & a & ~on).sum()),
                                        **template_comparison(dist[:,:,i//4],y,order[:n],known))
                        change = {}
                        if old:
                            b = prior[:, i]
                            change = dict(opened=int((fixed & ~b & a).sum()),closed=int((fixed & b & ~a).sum()),
                                          growth=rate(fixed)-float(b[fixed].mean()),
                                          conversion=float((a[batch] & ~b[batch]).mean()))
                        rows.append(dict(**meta, C=rate(known),R=1-rate(~known),auc=float(auc),
                                         fixed_far=rate(fixed),registered=rate(batch),
                                         known=int(known.sum()),unknown=int((~known).sum()),**change,**costs,**diag))
                        for c in order:
                            for d in np.unique(day):
                                subset = (y==c)&(day==d)
                                device.append(dict(**meta,tx=int(c),day=int(d),known=bool(c in order[:n]),
                                                   count=int(subset.sum()),accepted=int(a[subset].sum())))
                    prior, old = accept, n
    write(root/'metrics.json', rows)
    write(root/'device.json', device)
    print('SCORED',len(rows),len(device),flush=True)


if __name__=='__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text())
    root = Path.cwd().parents[1]/'runs'/cfg['run_id']
    if len(sys.argv)==2:
        assert Path.cwd().name==cfg['run_id']+'-release'
        root.mkdir()
        print('RUN', os.getpid(), Path.cwd(), flush=True)
        for stage in ['build','predict','score']:
            subprocess.run([sys.executable,'-u','-m','experiments.osr.waveform_source',
                            sys.argv[1],stage],check=True)
    else:
        {'build':build,'predict':predict,'score':score}[sys.argv[2]](root,cfg)
