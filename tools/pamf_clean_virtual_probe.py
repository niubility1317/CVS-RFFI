"""Compare hardware observability with matched probe order, before/after propagation."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'code')]
from experiments.pamf_open_ground.synthetic import FRESH,synthesize,score_features
from pamf_virtual_bank_diagnostic import field_embedding,evaluate,distances


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def describe(x,sd,m,condition):
    r=next(v for v in evaluate(x,sd) if v['condition']=='clean_sat')
    del r['condition']
    d=next(v for v in distances(x) if v['view']=='practical')
    return dict(seed=sd,method=m,condition=condition,**r,
                all_pair_win=d['paired_win'],all_direction=d['cosine'],
                all_signed_excess=d['excess_squared_pct'])


def pools(z,seed,method):
    """Offline clean upper-budget diagnostic; query grouping uses known simulated identities."""
    from experiments.pamf_open_ground.field_teacher import partition
    from experiments.pamf_open_ground.metrics import unit,ranking
    from experiments.pamf_open_ground.synthetic import schedule
    buckets={(s,q):[] for s in (5,33) for q in (1,33)}
    z=unit(z.astype(float))
    for a,b,scene,k,u in schedule(seed,30):
        left,right=partition(a,b)
        supports={5:unit(z[a,k,:5].mean(1)),33:unit(z[left].mean((0,2)))[k]}
        queries={1:z[b,:,5+scene],33:unit(z[right].mean((0,2)))}
        for (s,q),data in buckets.items():
            sim=queries[q]@supports[s].T
            best=sim[k].max(1)
            good=sim[k].diagonal()
            credit=(good==best)/(sim[k]==best[:,None]).sum(1)
            auc,oscr,_=ranking(best,sim[u].max(1),credit)
            sibling=sim[u].diagonal()
            pair=((good>sibling)+.5*(good==sibling)).mean()
            data.append([credit.mean(),auc,oscr,pair])
    for (s,q),data in buckets.items():
        vals=100*np.mean(data,axis=0)
        yield dict(method=method,seed=seed,support=s,query=q,
                   **dict(zip(['closed6','auc','oscr','pair_sibling'],vals)))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--clean-parent',type=Path,help='Paired E50 clean feature run (R40)')
    parser.add_argument('--pools',type=Path)
    a=parser.parse_args()
    diagnostic=[]
    clean_parent=a.clean_parent or a.folder
    detail=[]
    for sd in FRESH:
        after,before=synthesize(sd,'blend',True,return_clean=True)
        np.testing.assert_array_equal(before[:,:,:5],after[:,:,:5])
        for stage,x in [('before',before),('after',after)]:
            z=field_embedding(x)
            detail.append(describe(z,sd,'STF',stage))
            if a.pools and stage=='before':
                diagnostic.extend(pools(z,sd,'STF'))
        for m in ['E50']+sorted(read(a.folder/'status.json')['scored']):
            early=(clean_parent if m=='E50' else a.folder)/'virtual_diagnostic'/f'{m}_clean_{sd}.npy'
            late=(a.parent if m=='E50' else a.folder)/'virtual_diagnostic'/f'{m}_{sd}.npy'
            z0=np.load(early,allow_pickle=False)
            z1=np.load(late,allow_pickle=False)
            if a.pools:
                diagnostic.extend(pools(z0,sd,m))
            # The five registration records per cell are the same for both branches.
            np.testing.assert_allclose(z0[:,:,:5],z1[:,:,:5],rtol=1.e-4,atol=1.e-5)
            run=clean_parent/'tpair' if m=='E50' else a.folder/m
            state=read(run/'freeze.json')
            tau=state['initial_tau'] if m=='E50' else state['thresholds']['native']
            raw=read(run/'virtual_scores.json')['fresh'][str(sd)]
            clean=raw['clean_parent' if m=='E50' else 'clean_student']
            noisy=(read(a.parent/'eratio/virtual_scores.json')['fresh'][str(sd)]['parent']
                   if m=='E50' else raw['student'])
            for stage,x,record in [('before',z0,clean),('after',z1,noisy)]:
                actual=score_features(x,tau,sd)
                if any(abs(v-record[k])>1.e-9 for k,v in actual.items()):
                    raise ValueError(f'Unpaired radio {m} {sd} {stage}')
                observed=describe(x,sd,m,stage)
                for key in ('auc','oscr'):
                    if abs(100*actual[key]-observed[key+'_sibling'])>1.e-8:
                        raise ValueError('Unexpected registration task')
                detail.append(observed)
    if a.pools:
        with a.pools.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(diagnostic[0]))
            w.writeheader()
            w.writerows(diagnostic)
    with a.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)


if __name__=='__main__':
    main()
