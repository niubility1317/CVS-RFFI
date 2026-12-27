"""Descriptive paired main effects and interactions; no query-derived parameters."""
import csv
import itertools
import sys
from pathlib import Path
import numpy as np


def read(f):
    with f.open(encoding='utf-8-sig') as p:
        return list(csv.DictReader(p))


def write(f,rows):
    with f.open('x',encoding='utf-8-sig',newline='') as p:
        writer=csv.DictWriter(p,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    selected={}
    for j in (62,63):
        folder=out.parents[1]/(out.parent.name[:-2]+str(j))/'results'
        metrics={(r['path'],r['n'],r['subset'],r['arm']):r for r in read(folder/'metrics.csv')}
        for v in read(folder/'mixture.csv'):
            key=v['path'],v['n'],v['subset'],v['arm']
            r=metrics[key]
            dt=int(v['arm'].startswith(('residual_','cond_raw_')))
            wt=int(v['arm'].startswith(('residual_','raw_cond_')))
            agg=int(v['arm'].endswith('_mix'))
            assert (dt==wt)==(j==62)
            row=dict(path=v['path'],n=v['n'],subset=v['subset'],code=f'{dt}{wt}{agg}',run=j,
                     arm=v['arm'],strength=abs(float(v['fit_sd'])*float(v['scale'])))
            row.update({k:float(r[k]) for k in ('C','A','R','loss','H','auc','upper_R')})
            row.update({k:float(v[k]) for k in ('hit_auc','miss_auc','known_auc')})
            selected.setdefault(key[:3],{})[dt,wt,agg]=row
    rows=[]
    summary=[]
    axes=['direction','strength','scope']
    for key,block in selected.items():
        assert len(block)==8
        for cell in sorted(block):
            v=block[cell]
            assert abs(v['strength']-block[1-cell[0],cell[1],cell[2]]['strength'])<1e-10
            rows.append(v)
        for degree in range(1,4):
            for cols in itertools.combinations(range(3),degree):
                effect=dict(path=key[0],n=key[1],subset=key[2],term='_'.join(axes[c] for c in cols))
                for metric in ('C','A','R','H','auc','upper_R','hit_auc','miss_auc','known_auc'):
                    effect[metric]=sum(np.prod([2*idx[c]-1 for c in cols])*row[metric]
                                       for idx,row in block.items())/(2**(3-degree))
                summary.append(effect)
    assert len(rows)==192 and len(summary)==168
    write(out/'factorial.csv',rows)
    write(out/'effects.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]))
