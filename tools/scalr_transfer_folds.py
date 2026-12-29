"""Support-only folds for WiSig. No deployment query, test labels or other RX at fit time."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.pamf_phase2_practical.milkr import (
    scalr_cohort as fold, scalr_renew as renew, scalr_resample as votes,
    scalr_pressure as pressure, scalr_wave as wave, scalr_pagr_fusion as dual)
from experiments.pamf_phase2_practical.milkr.scalr_transfer import physical_folds


def load(folder):
    features = []
    for view in ('raw', 'pagr'):
        with np.load(folder/view/'local-20.npz', allow_pickle=False) as f:
            assert np.array_equal(f['y'], np.arange(130)//5)
            assert f['version'].item().startswith('aligned/')
            if features:
                assert np.array_equal(f['ids'], ids) and np.array_equal(f['names'], names)
            else:
                ids, names, rule = f['ids'], f['names'], json.loads(f['fixed'].item())
                version = f['version'].item()
            features.append({k[2:]:f[k] for k in f if k.startswith('f_')})
    with np.load(folder/'raw/wave-20.npz', allow_pickle=False) as f:
        assert f['stage'].item() == version and len(set(ids)) == len(ids)
        z = f['support']
        for feat in features:
            feat['observed_iq'] = np.stack((z.real, z.imag), 1)
    return features, ids, rule


def inner_scores(feat, y, ids, rule, tr, te):
    history, states, results = [], [], {}
    w = None
    prev = 0
    for count in (6, 11, 16, 26):
        train = tr[(y[tr] >= prev) & (y[tr] < count)]
        trial = fold.subset(feat, train)
        iq = trial.pop('observed_iq')
        h = fold.inner_step(trial, y[train], ids[train], rule, history, shots=4)
        h = replace(h, path='S0Q0', version='held'+str(count))
        assert set(h.ids).isdisjoint(ids[te])
        history.append(h)
        w = wave.Wave.append(h, iq, w)
        committee = votes.Committee.fit(h) if prev else None
        support = pressure.Pressure.fit(history) if prev else None
        states.append(((w, committee, support), renew.Bank.fit(h,w)))
        test = te[y[te] < count]
        result = renew.infer(history, states, fold.subset(feat,test),
                             only='neighbor', primary='neighbor')
        results[count] = result[0]['neighbor']
        prev = count
    return results


def plan(ids, seed):
    n = len(ids)
    order = np.arange(n//5)
    rng = np.random.default_rng(seed)
    if seed:
        rng.shuffle(order[6:])
    ix = (order[:,None]*5+np.arange(5)).ravel()
    labels = np.arange(n)//5
    held = np.stack([b for _,b in physical_folds(labels, ids[ix])],1)
    if seed:
        held = np.stack([rng.permutation(row) for row in held])
    for te in held.T:
        tr = np.setdiff1d(np.arange(n), te)
        yield ix, labels, tr, te


def replay(folder, seed, dest):
    features, ids, rule = load(folder)
    rows = {}
    for j,(ix,y,tr,te) in enumerate(plan(ids,seed)):
        for side, feat in zip(('raw','pagr'),features,strict=True):
            vals = inner_scores(fold.subset(feat,ix), y, ids[ix], rule, tr,te)
            for count,a in vals.items():
                values = rows.setdefault(side+str(count), np.full((5*count,count),np.nan))
                values[te[y[te]<count]] = a
        print('FOLD',folder.name,seed,j,flush=True)
    assert all(np.isfinite(v).all() for v in rows.values())
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/f'{folder.name}-{seed}.npz').open('xb') as out:
        np.savez_compressed(out,**rows)
    for name, values in rows.items():
        print(name, (values.argmax(1)==np.arange(len(values))//5).sum(), len(values),flush=True)


def evaluate(root, folds, seeds, *, steering=False, continuity=False, trust=False, stacking=False):
    from experiments.pamf_phase2_practical.milkr import scalr_paired_metric as new
    trust = trust or stacking
    continuity = continuity or trust
    for rx in ['1-1', '14-7']:
        features, ids, rule = load(root/rx)
        for seed in seeds:
            rows = {}
            with np.load(folds/f'{rx}-{seed}.npz',allow_pickle=False) as cache:
                original = dict(cache)
            for ix, y, tr, te in plan(ids,seed):
                for size in (6,11,16,26):
                    s, q = tr[y[tr]<size], te[y[te]<size]
                    r,p = [original[side+str(size)][q] for side in ('raw','pagr')]
                    bank = new.views(*[fold.subset(f,ix[s]) for f in features])
                    test = new.views(*[fold.subset(f,ix[q]) for f in features])
                    x,v,t,k = new.matrices(*bank,bank)
                    op = new.Domain.fit(bank[0],y[s],y[s]<size,x,v,t)
                    x,v,t,k = new.matrices(*test,bank)
                    a,b,c = op.evidence(test[0],x,v,t)
                    close = k.reshape(len(q),size,-1).max(2)
                    variants = dict(raw=r,pagr=p,mean=(r+p)/2,
                                    direct=new.revise(r,a,c,close),
                                    transfer=new.revise((r+p)/2,a,b,close))
                    if steering or continuity:
                        from experiments.pamf_phase2_practical.milkr.scalr_pool_steer import Angular,add_evidence
                        model = Angular.fit(bank[0],y[s],y[s]<size)
                        old = Angular.fit(bank[0],y[s],y[s]<6)
                        evidence = model.evidence(test[0])
                        score = variants['transfer']
                        variants.update(steer=add_evidence(score,evidence),
                                        ac_direct=add_evidence(variants['direct'],evidence),
                                        phase_raw=add_evidence(score,model.evidence(test[0],initial=True)),
                                        oldmap=add_evidence(score,old.evidence(test[0])))
                    if continuity:
                        from experiments.pamf_phase2_practical.milkr.scalr_continuity import contest
                        cut = {6:0,11:6,16:11,26:16}[size]
                        for side,ancestry,baseline,combined in [(2,p,'steer',b),(1,r,'ac_direct',c)]:
                            train = new.similarity(bank[side],bank[side])
                            cross = new.similarity(test[side],bank[side])
                            cosine = new.Metric.fit(train,y[s],y[s]<size).evidence(cross)
                            peak = cross.reshape(len(q),size,-1).max(2)
                            args = variants[baseline],ancestry,close,cosine,peak,combined,cut
                            first,second,third = contest(*args)
                            if side==2:
                                variants.update(recovered_metric=first,reclaim=second,continuity=third,
                                    gentle=contest(*args,strength=.125)[2])
                            else:
                                variants['native'] = third
                    if trust:
                        from experiments.pamf_phase2_practical.milkr.scalr_trust import Trust, combine
                        for key,donor in [('trust', y[s]<size), ('trust_old', y[s]<6)]:
                            model = Trust.calibrate(None,bank[1:],y[s],donor)
                            variants[key] = combine(variants['native'],variants['continuity'],model.weight)
                    if stacking:
                        from experiments.pamf_phase2_practical.milkr.scalr_stacking import held_views, solve, apply
                        seq = tuple(c for c in (6,11,16,26) if c<=size)
                        train_views = [fold.subset(feat,ix[s]) for feat in features]
                        mix,dn,dr,dp = held_views(train_views,y[s],ids[ix[s]],rule,seq)
                        coef = solve(y[s],mix,dr,dp)
                        if size==6:
                            anchor = coef
                        variants.update(stack=apply(variants['trust'],coef,r,p),
                                        stack_old=apply(variants['trust'],anchor,r,p),
                                        stack_direct=apply(variants['native'],solve(y[s],dn,dr),r))
                    for key, val in variants.items():
                        rows.setdefault((size,key),np.full(5*size,-1))[q] = val.argmax(1)
            for (size,key), pred in rows.items():
                assert (pred>=0).all()
                hit = pred == y[:size*5]
                yield [rx,seed,size,key,int(hit[:30].sum()),int(hit[30:].sum()),int(hit.sum()),len(hit)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('seeds',nargs='+',type=int)
    a = parser.parse_args()
    for seed in a.seeds:
        replay(a.folder,seed,a.dest)
