"""Within-day, leave-one-out mechanism check on enrolled target support only."""
import csv
from pathlib import Path
import sys

import numpy as np

from experiments.osr import registration_wccn as w


def evaluate(x):
    n = len(x)
    totals = {m: [] for m in ('control','fixed','rolling')}
    ix = np.arange(n)
    for i in range(5):
        bank = np.delete(x, i, axis=1)
        q = x[:,i]
        for mode in totals:
            if mode == 'control':
                support, test = bank, q
            else:
                metric = w.fit(bank[:6] if mode=='fixed' else bank)
                support, test = w.apply(bank, metric), w.apply(q, metric)
            test = test[:,[j for j,d in w.VIEWS]].astype(float)
            centers = support[:,:,[j for j,d in w.VIEWS]].mean(1,dtype=float)
            centers /= np.maximum(np.linalg.norm(centers,axis=-1,keepdims=True),1e-12)
            test /= np.maximum(np.linalg.norm(test,axis=-1,keepdims=True),1e-12)
            sim = np.einsum('ivd,jvd->ijv',test,centers,optimize=True)
            own = sim[ix,ix].copy()
            sim[ix,ix] = -np.inf
            gap = own-sim.max(1)
            pair = ((sim<own[:,None,:]).sum(1)-1+.5*(sim==own[:,None,:]).sum(1))/(n-1)
            totals[mode].append(np.stack((own,gap,pair,gap>0),axis=-1))
    for mode, stats in totals.items():
        values = np.stack(stats)
        metric = None if mode=='control' else w.fit(x if mode=='rolling' else x[:6])
        for j in range(4):
            s = slice(8*j,8*j+8)
            a = values[:,:,s].mean(axis=(0,1,2))
            rho, cost, strength = 1., 0, 1.
            if metric is not None:
                rho = np.mean([r for v,g,r in metric[s]])
                cost = sum(v.nbytes+g.nbytes for v,g,r in metric[s])
                strength = np.mean([1+g.min(initial=0.) for v,g,r in metric[s]])
            yield (n,mode,('raw','dura')[j//2],('mapped','native')[j%2],*a,rho,cost,strength)


def main(folder,destination):
    rows = []
    for n in (6,11,16,26):
        model = w.Membership.load(folder/f'state-{n}.npz')
        assert len(model.names)==n
        rows.extend(evaluate(model.gate.x))
    with destination.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('n','mode','path','group','own','gap','pair_win','top1','rho','operator_bytes','minimum_gain'))
        writer.writerows(rows)
    print('enrollment-only',len(rows))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
