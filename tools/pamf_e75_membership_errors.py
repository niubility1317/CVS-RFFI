"""Post-score error accounting for the frozen R48 virtual membership predictions."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.pamf_open_ground.metrics import unit
from experiments.pamf_open_ground.synthetic import schedule
from experiments.pamf_open_ground.worker import SCENES


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranks(best,other,credit):
    scores=other.max(axis=-1)
    gaps=best[:,:,None]-scores[:,None,:]
    wins=((gaps>0)+.5*(gaps==0)).mean(axis=-1)
    return wins,wins*credit


def decisions(known,unknown,unrelated,tau):
    g=known.diagonal(axis1=-2,axis2=-1)
    competitor=np.where(np.eye(6,dtype=bool),-np.inf,known).max(axis=-1)
    best=known.max(axis=-1)
    neg=unknown.max(axis=-1)
    credit=(g==best)/(known==best[...,None]).sum(axis=-1)
    auc,oscr=ranks(best,unknown,credit)
    other_auc,other_oscr=ranks(best,unrelated,credit)
    first=g>competitor
    unique=(g>=tau)&(competitor<tau)
    overlap=first&(competitor>=tau)
    below=first&(g<tau)
    bad=~first
    if not np.all(bad.astype(int)+unique+overlap+below==1):
        raise ValueError('Probe accounting mismatch')
    return dict(S=unique,rank_fail=bad,first_below=below,first_overlap=overlap,
                auc=auc,oscr=oscr,unrelated_auc=other_auc,unrelated_oscr=other_oscr,
                unrelated_R=unrelated.max(axis=-1)<tau,
                closed6=credit,A=credit*(best>=tau),lost=credit*(best<tau),
                incorrect_accept=(1-credit)*(best>=tau),R=neg<tau,
                own95=g>=tau,reject5=competitor<tau,
                sibling_false_accept=(neg>=tau)*(unknown.diagonal(axis1=-2,axis2=-1)==neg)
                                      /(unknown==neg[...,None]).sum(axis=-1))


def observe(z,plan,tau):
    z=unit(z.astype(np.float64))
    known=[]
    outside=[]
    unrelated=[]
    for a,b,s,k,u in plan:
        c=unit(z[a,k,:5].mean(1))
        known.append(z[b,k,5+s]@c.T)
        outside.append(z[b,u,5+s]@c.T)
        # The very same receiver, packet slot and registered gallery are retained.
        # Both members of each of the twelve non-enrolled families are controls.
        mask=np.ones(36,dtype=bool)
        mask[k]=False
        mask[u]=False
        group=np.flatnonzero(mask)
        if len(group)!=24 or np.isin(group%18,k%18).any():
            raise ValueError('Unrelated family control not disjoint')
        unrelated.append(z[b,group,5+s]@c.T)
    return decisions(np.stack(known),np.stack(outside),np.stack(unrelated),tau)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    cfg=load(ROOT/'configs/pamf_transfer_48.json')
    results=[]
    for row,seed in cfg['seeds'].items():
        published=load(args.artifacts/row/'complete.json')['results']
        ref={(r['method'],r['population'],r['phase']):r for r in published}
        for sd in cfg['populations']:
            plan=schedule(sd,30)
            scenes=np.asarray([s for _,_,s,_,_ in plan])
            if not np.all(np.bincount(scenes,minlength=6)==30):
                raise ValueError('Unbalanced scenarios')
            for m in cfg['methods']:
                f=args.artifacts/'frozen_features'/row/f'{m}_{sd}.npy'
                x=np.load(f,allow_pickle=False)
                for phase,z in zip(('after','before'),x,strict=True):
                    original=ref[m,sd,phase]
                    terms=observe(z,plan,original['threshold'])
                    for k in ('closed6','A','R','auc','oscr'):
                        if abs(terms[k].mean()-original[k])>1.e-10:
                            raise ValueError(f'Unmatched {k} on {row}, {sd}, {m}, {phase}')
                    for sc,mask in [('six',scenes>=0)]+[(name,scenes==i) for i,name in enumerate(SCENES[1:])]:
                        results.append(dict(method=m,seed=seed,population=sd,phase=phase,scene=sc,
                                            queries=int(mask.sum()*6),
                                            **{k:100*v[mask].mean() for k,v in terms.items()}))
    save(args.results/'error_blocks.csv',results)
    summaries=[]
    for m in cfg['methods']:
        for seed in [*cfg['seeds'].values(),'mean']:
            for phase in ('after','before'):
                for sc in ['six',*SCENES[1:]]:
                    rows=[r for r in results if r['method']==m and (seed=='mean' or r['seed']==seed)
                          and r['phase']==phase and r['scene']==sc]
                    expected=24*(3 if seed=='mean' else 1)
                    if len(rows)!=expected:
                        raise ValueError('Missing population')
                    summaries.append(dict(method=m,seed=seed,phase=phase,scene=sc,
                                          **{k:np.mean([r[k] for r in rows]) for k in terms}))
    save(args.results/'error_summary.csv',summaries)
    print('Verified memberships',len(results),'summaries',len(summaries))


if __name__=='__main__':
    main()
