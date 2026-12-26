"""Mechanism diagnostic. Read only R18 support states, never predictions or score tables."""
import csv
from pathlib import Path
import sys

import numpy as np

from experiments.pamf_phase2_practical.milkr.scalr_shared import Head, domain, project


def held_quality(state):
    x, y = state.x, state.y
    for fold in range(2):
        hold = (y<6) & (y%2==fold)
        valid = x[hold].reshape(3,state.k,8,64)
        centered = (valid - valid.mean(1,keepdims=True)).reshape(-1,8,64)
        # Profile out the unknown isotropic scale on the same held identities for every arm.
        for mode in ('identity','old','joint'):
            name = mode if mode == 'identity' else mode+str(fold)
            w, df, rho = domain(x, y, name)
            z = np.einsum('nvi,vij->nvj', centered, w)
            # Expected length, relative to the untransformed held residual.
            d = centered.shape[-1]
            ll = (np.linalg.slogdet(w)[1] / d -
                  .5*np.log((z**2).sum((0,2)) / (centered**2).sum((0,2))))
            u = project(x[hold],w).reshape(3,state.k,-1)
            spread = np.sum((u-u.mean(1,keepdims=True))**2)/(3*(state.k-1))
            mu = u.mean(1)
            between = np.sum((mu-mu.mean(0))**2)/2
            yield dict(path=state.path, fold=fold, mode=mode, df=df,
                       shrinkage=float(rho.mean()), nats_per_dimension=float(ll.mean()),
                       between_within=float(between/spread), positive_views=int((ll>0).sum()))


def main(folder):
    rows = []
    for file in sorted(folder.glob('S?Q?/*/joint-20.npz')):
        state = Head.load(file)
        if state.k != 5 or len(state.classes)!=26:
            raise ValueError('R18 K5/N20 required')
        for row in held_quality(state):
            rows.append(dict(rx=file.parent.name, **row))
    if not rows:
        raise ValueError('No registered support states')
    with (folder/'support_contrasts.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for path in sorted(set(r['path'] for r in rows)):
        for mode in ('identity','old','joint'):
            group = [r for r in rows if r['path']==path and r['mode']==mode]
            print(path,mode,len(group),np.mean([[r['nats_per_dimension'],r['between_within'],r['positive_views']]
                                               for r in group],axis=0))


if __name__=='__main__':
    main(Path(sys.argv[1]))
